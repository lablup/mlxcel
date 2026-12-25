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

//! Incremental tool-call streaming (#2396): every case feeds one model output
//! one character at a time (and under other chunkings) and checks the
//! streamed calls against the authoritative `parse_tool_calls` result.

use std::collections::BTreeMap;

use serde_json::json;

use super::{IncrementalToolCallStreamer, ToolCallStreamEvent};
use crate::server::panic_report::tests::MARKER;
use crate::server::tool_calls::parse_tool_calls;
use crate::server::types::request::{FunctionDefinition, Tool};
use crate::test_support::log_capture::LogCapture;

fn tool(name: &str, parameters: serde_json::Value) -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: FunctionDefinition {
            name: name.to_string(),
            description: None,
            parameters: Some(parameters),
        },
    }
}

fn tools() -> Vec<Tool> {
    vec![
        tool(
            "get_weather",
            json!({"type": "object", "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"}
            }}),
        ),
        tool(
            "get_time",
            json!({"type": "object", "properties": {"tz": {"type": "string"}}}),
        ),
    ]
}

/// What a client accumulates from the events, per call index.
#[derive(Debug, Default, Clone, PartialEq)]
struct Call {
    name: String,
    id: String,
    arguments: String,
    deltas: usize,
}

fn collect(events: &[ToolCallStreamEvent]) -> BTreeMap<usize, Call> {
    let mut calls: BTreeMap<usize, Call> = BTreeMap::new();
    for event in events {
        match event {
            ToolCallStreamEvent::Start { index, name, id } => {
                assert!(
                    !calls.contains_key(index),
                    "index {index} started twice: {events:?}"
                );
                calls.insert(
                    *index,
                    Call {
                        name: name.clone(),
                        id: id.clone(),
                        ..Call::default()
                    },
                );
            }
            ToolCallStreamEvent::ArgsDelta { index, delta } => {
                let call = calls
                    .get_mut(index)
                    .unwrap_or_else(|| panic!("delta before start for {index}: {events:?}"));
                assert!(!delta.is_empty(), "empty delta");
                call.arguments.push_str(delta);
                call.deltas += 1;
            }
        }
    }
    calls
}

fn feed_pieces(
    pieces: &[&str],
    tools: &[Tool],
    choice: Option<&str>,
    primed: bool,
) -> (IncrementalToolCallStreamer, Vec<ToolCallStreamEvent>) {
    let mut streamer = IncrementalToolCallStreamer::new(tools, choice, primed);
    let mut events = Vec::new();
    for piece in pieces {
        events.extend(streamer.feed(piece));
    }
    (streamer, events)
}

fn per_char(text: &str) -> Vec<&str> {
    text.char_indices()
        .map(|(i, c)| &text[i..i + c.len_utf8()])
        .collect()
}

fn chunkings(text: &str) -> Vec<Vec<&str>> {
    let bounds: Vec<usize> = text
        .char_indices()
        .map(|(i, _)| i)
        .chain([text.len()])
        .collect();
    let mut out = vec![vec![text], per_char(text)];
    for width in [2usize, 3, 7, 13] {
        let mut pieces = Vec::new();
        let mut i = 0;
        while i + 1 < bounds.len() {
            let j = (i + width).min(bounds.len() - 1);
            pieces.push(&text[bounds[i]..bounds[j]]);
            i = j;
        }
        out.push(pieces);
    }
    out
}

/// Feed `text` per character and require every streamed call to match the
/// final parse exactly: same index, same name, and the concatenated deltas
/// equal to the final `arguments`.
fn assert_streams_like_final(
    text: &str,
    choice: Option<&str>,
    primed: bool,
) -> BTreeMap<usize, Call> {
    let tools = tools();
    // The final parse gets the prompt state the streamer gets (#4067).
    let parsed =
        crate::server::tool_calls::parse_tool_calls_with_context(text, Some(&tools), primed);
    let mut first: Option<BTreeMap<usize, Call>> = None;
    for pieces in chunkings(text) {
        let (_, events) = feed_pieces(&pieces, &tools, choice, primed);
        let calls = collect(&events);
        for (index, call) in &calls {
            let final_call = parsed
                .tool_calls
                .get(*index)
                .unwrap_or_else(|| panic!("streamed index {index} not in {parsed:?}"));
            assert_eq!(call.name, final_call.name, "name of call {index}");
            assert_eq!(call.arguments, final_call.arguments, "arguments of {index}");
        }
        let shape: BTreeMap<usize, (String, String)> = calls
            .iter()
            .map(|(i, c)| (*i, (c.name.clone(), c.arguments.clone())))
            .collect();
        if let Some(first) = &first {
            let first_shape: BTreeMap<usize, (String, String)> = first
                .iter()
                .map(|(i, c)| (*i, (c.name.clone(), c.arguments.clone())))
                .collect();
            assert_eq!(shape, first_shape, "chunking changed the result");
        } else {
            first = Some(calls);
        }
    }
    let (_, events) = feed_pieces(&per_char(text), &tools, choice, primed);
    collect(&events)
}

const HERMES: &str = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n</tool_call>";

#[test]
fn literal_bracket_thinking_opener_keeps_following_tool_call_live() {
    let tools = [serde_json::from_value(serde_json::json!({
        "type": "function", "function": {"name": "weather"}
    }))
    .unwrap()];
    let mut streamer = IncrementalToolCallStreamer::new(&tools, None, false);
    assert!(streamer.feed_literal("[").is_empty());
    assert!(streamer.feed("THINK]").is_empty());
    let events =
        streamer.feed_literal(r#"<tool_call>{"name":"weather","arguments":{}}</tool_call>"#);
    assert!(events.iter().any(|event| matches!(event,
        ToolCallStreamEvent::Start { name, .. } if name == "weather")));
}

#[test]
fn public_call_records_support_exhaustive_literals() {
    let parsed = crate::server::tool_calls::ParsedToolCall {
        name: "example".into(),
        arguments: "{}".into(),
        id: None,
    };
    let streamed = super::StreamedToolCall {
        index: 0,
        name: parsed.name,
        id: "call_example".into(),
        sent: parsed.arguments,
    };
    assert_eq!(streamed.sent, "{}");
}

const INKLING_HEADER: &str = "<|message_model|>get_weather<|content_invoke_tool_json|>";
const INKLING_BODY: &str = r#"{"name":"get_weather","args":{"city":"Paris"}}"#;

#[test]
fn inkling_arguments_arrive_in_multiple_deltas() {
    let text = format!("{INKLING_HEADER}{INKLING_BODY}<|end_message|>");
    let calls = assert_streams_like_final(&text, None, false);
    assert_eq!(calls.len(), 1);
    assert!(calls[&0].deltas >= 2);
}

#[test]
fn inkling_argument_start_requires_a_key_quote_or_empty_object() {
    for next in ["\"", "}"] {
        let prefix = format!(r#"{INKLING_HEADER}{{"name":"get_weather","args":{{   "#);
        let (mut streamer, events) = feed_pieces(&per_char(&prefix), &tools(), None, false);
        assert!(events.is_empty());
        let calls = collect(&streamer.feed(next));
        assert_eq!(calls[&0].arguments, format!("{{   {next}"));
    }
}

#[test]
fn inkling_length_ignores_message_marker_in_arguments() {
    let raw = concat!(
        "before<|message_model|>write_file<|content_invoke_tool_json|>",
        r#"{"name":"write_file","args":{"content":"<|message_model|>"}}"#
    );
    assert_eq!(
        super::inkling::inkling_output_at_limit(raw, "length"),
        Some("before")
    );
}

#[test]
fn inkling_length_excludes_open_call_even_after_json_closes() {
    for body in [r#"{"name":"get_weather","args":{"city":"Par"#, INKLING_BODY] {
        let text = format!("Before.{INKLING_HEADER}{body}");
        let (streamer, events) = feed_pieces(&per_char(&text), &tools(), None, false);
        assert!(!events.is_empty());
        let prefix = super::inkling::inkling_output_at_limit(&text, "length").unwrap();
        assert_eq!(prefix, "Before.");
        let mut parsed = parse_tool_calls(prefix, Some(&tools()));
        let final_plan = streamer.plan_final(&mut parsed.tool_calls, "length-test");
        assert!(final_plan.calls.is_empty());
        assert_eq!(final_plan.orphans, [0]);
        assert!(super::inkling::inkling_output_at_limit(&text, "stop").is_none());
    }
}

#[test]
fn inkling_streams_only_object_args_in_framed_invokes() {
    for header in [
        "<|content_invoke_tool_json|>",
        "<|message_model|>f<|content_text|>",
        "<|message_model|>f<|content_text|><|content_invoke_tool_json|>",
    ] {
        let text = format!("{header}{INKLING_BODY}<|end_message|>");
        assert!(
            feed_pieces(&per_char(&text), &tools(), None, false)
                .1
                .is_empty()
        );
        assert!(
            parse_tool_calls(&text, Some(&tools()))
                .tool_calls
                .is_empty()
        );
    }
    for body in [
        r#"{"name":"get_weather","args":"wrong"}"#,
        r#"{"args":null,"name":"get_weather"}"#,
        r#"{"name":"get_weather","args":{BAD}}"#,
        r#"{"name":"get_weather","args":{   BAD}}"#,
        r#"{"name":"get_weather"}garbage"#,
        r#"{"name":"get_weather","extra":[bad]}"#,
    ] {
        let text = format!(
            "{INKLING_HEADER}{body}<|end_message|>{INKLING_HEADER}{INKLING_BODY}<|end_message|>"
        );
        let calls = assert_streams_like_final(&text, None, false);
        assert_eq!(calls.len(), 1);
        assert!(calls.contains_key(&0));
    }
}

#[test]
fn malformed_inkling_frame_cannot_claim_its_siblings_id() {
    for valid_n in [1, 2] {
        let text = format!(
            r#"🌤{INKLING_HEADER}{{"name":"get_weather","args":{{"n":1}}}} junk<|end_message|>{INKLING_HEADER}{{"name":"get_weather","args":{{"n":{valid_n}}}}}<|end_message|>"#
        );
        for pieces in chunkings(&text) {
            let (streamer, events) = feed_pieces(&pieces, &tools(), None, false);
            let calls = collect(&events);
            assert_eq!(calls.len(), 2);
            let (parsed, origins) = crate::server::tool_calls::parse_tool_calls_for_stream(
                &text,
                Some(&tools()),
                false,
            );
            let mut parsed = parsed.tool_calls;
            let plan = streamer.plan_final_with_origins(&mut parsed, &origins, "req");
            assert_eq!(plan.orphans, [0]);
            assert_eq!(plan.calls.len(), 1);
            assert_eq!(plan.calls[0].index, 1);
            assert_eq!(plan.calls[0].streamed, Some(1));
            assert_eq!(plan.calls[0].remainder.as_deref(), Some(""));
            assert_eq!(parsed[0].id.as_deref(), Some(calls[&1].id.as_str()));
            assert_ne!(calls[&0].id, calls[&1].id);
        }
    }
}

#[test]
fn inkling_missing_args_precedes_sibling_and_reformatted_args_reconcile() {
    let text = format!(
        r#"{INKLING_HEADER}{{"name":"get_weather"}}<|end_message|>{INKLING_HEADER}{{"args": {{ "city": "Paris" }}, "name":"get_weather"}}<|end_message|>"#
    );
    let (st, events) = feed_pieces(&per_char(&text), &tools(), None, false);
    let calls = collect(&events);
    assert_eq!(calls.len(), 2);
    assert!(matches!(
        &events[0],
        ToolCallStreamEvent::Start { index: 0, .. }
    ));
    assert!(
        matches!(&events[1], ToolCallStreamEvent::ArgsDelta { index: 0, delta } if delta == "{}")
    );
    assert!(matches!(
        &events[2],
        ToolCallStreamEvent::Start { index: 1, .. }
    ));
    let (mut parsed, origins) =
        crate::server::tool_calls::parse_tool_calls_for_stream(&text, Some(&tools()), false);
    let plan = st.plan_final_with_origins(&mut parsed.tool_calls, &origins, "req");
    assert!(plan.orphans.is_empty());
    assert_eq!(parsed.tool_calls[0].arguments, "{}");
    assert_eq!(parsed.tool_calls[1].arguments, calls[&1].arguments);
    assert_eq!(plan.calls[1].remainder.as_deref(), Some(""));
}

#[test]
fn hermes_call_streams_its_raw_arguments_per_character() {
    let calls = assert_streams_like_final(HERMES, None, false);
    assert_eq!(calls.len(), 1);
    let call = &calls[&0];
    assert_eq!(call.name, "get_weather");
    assert_eq!(call.arguments, r#"{"city": "Paris", "days": 3}"#);
    assert!(call.deltas > 1, "{call:?}");
    assert!(call.id.starts_with("call_"));
}

#[test]
fn two_call_mistral_bracket_reply_streams_both_calls() {
    let text = r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}get_time[ARGS] {"tz": "UTC"}"#;
    let calls = assert_streams_like_final(text, None, false);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[&0].name, "get_weather");
    assert_eq!(calls[&0].arguments, r#"{"city": "Paris"}"#);
    assert_eq!(calls[&1].name, "get_time");
    assert_eq!(calls[&1].arguments, r#"{"tz": "UTC"}"#);
    assert!(calls.values().all(|c| c.deltas > 1));
}

const QWEN: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nSan Francisco \"Bay\"\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";

#[test]
fn qwen3_coder_string_and_integer_parameters_stream_as_compact_json() {
    let calls = assert_streams_like_final(QWEN, None, false);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[&0].arguments,
        r#"{"city":"San Francisco \"Bay\"","days":3}"#
    );

    // The string parameter streams before its `</parameter>` arrives.
    let tools = tools();
    let mut streamer = IncrementalToolCallStreamer::new(&tools, None, false);
    let close = QWEN.find("</parameter>").expect("close tag");
    let mut deltas_before_close = 0usize;
    let mut fed = 0usize;
    for piece in per_char(QWEN) {
        let events = streamer.feed(piece);
        fed += piece.len();
        if fed <= close {
            deltas_before_close += events
                .iter()
                .filter(|e| matches!(e, ToolCallStreamEvent::ArgsDelta { .. }))
                .count();
        }
    }
    // `{` and `"city":"` open the object; the value itself adds more.
    assert!(
        deltas_before_close >= 4,
        "only {deltas_before_close} deltas before </parameter>"
    );
}

#[test]
fn qwen3_coder_untyped_parameters_stream_like_final() {
    // #4086: an untyped Qwen3-Coder parameter keeps scalar text and decodes a
    // JSON object/array only when its `properties` entry exists; the
    // incremental streamer and the final parse must produce the same arguments
    // for both shapes.
    let cases = [
        (
            "absent_scalar",
            "<function=get_weather>\n<parameter=n>\n5\n</parameter>\n</function>",
        ),
        (
            "absent_container",
            "<function=get_weather>\n<parameter=payload>\n{\"a\": 1}\n</parameter>\n</function>",
        ),
        (
            "absent_string",
            "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>",
        ),
    ];
    for (name, body) in cases {
        let text = format!("<tool_call>\n{body}\n</tool_call>");
        let calls = assert_streams_like_final(&text, None, false);
        assert!(!calls.is_empty(), "{name}: no streamed call");
    }
    // An untyped entry in `properties` (`count: {}`) keeps scalar text; a
    // declared string keeps text too.
    let tools = vec![tool(
        "get_weather",
        json!({"type": "object", "properties": {"count": {}, "payload": {}, "city": {"type": "string"}}}),
    )];
    let text = "<tool_call>\n<function=get_weather>\n<parameter=count>\n3\n</parameter>\n<parameter=payload>\n{\"a\": 1}\n</parameter>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
    let parsed = crate::server::tool_calls::parse_tool_calls(text, Some(&tools));
    let args: serde_json::Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
    assert_eq!(args["count"], "3");
    assert_eq!(args["payload"], json!({"a": 1}));
    assert_eq!(args["city"], "Paris");
    let mut streamer = IncrementalToolCallStreamer::new(&tools, None, false);
    let mut events = Vec::new();
    for piece in per_char(text) {
        events.extend(streamer.feed(piece));
    }
    let calls = collect(&events);
    assert_eq!(calls[&0].arguments, parsed.tool_calls[0].arguments);
}

#[test]
fn named_tool_choice_never_streams_the_other_call() {
    let text = concat!(
        "<tool_call>{\"name\": \"get_time\", \"arguments\": {\"tz\": \"UTC\"}}</tool_call>\n",
        "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}</tool_call>"
    );
    let calls = assert_streams_like_final(text, Some("get_weather"), false);
    assert_eq!(calls.keys().copied().collect::<Vec<_>>(), vec![1]);
    assert_eq!(calls[&1].name, "get_weather");
    assert_eq!(calls[&1].arguments, r#"{"city": "Oslo"}"#);
}

#[test]
fn calls_inside_thinking_are_not_streamed() {
    let call = r#"<tool_call>{"name": "get_time", "arguments": {"tz": "UTC"}}</tool_call>"#;
    let text = format!("<think>maybe {call}</think>\n{HERMES}");
    let calls = assert_streams_like_final(&text, None, false);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[&0].name, "get_weather");

    // A primed prompt: the output opens inside the thinking block.
    let primed = format!("maybe {call}</think>\n{HERMES}");
    let calls = assert_streams_like_final(&primed, None, true);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[&0].name, "get_weather");
}

#[test]
fn unknown_tools_take_no_index() {
    let text = concat!(
        "<tool_call>{\"name\": \"launch\", \"arguments\": {}}</tool_call>",
        "<tool_call>{\"name\": \"functions.get_time\", \"arguments\": {\"tz\": \"UTC\"}}</tool_call>"
    );
    let calls = assert_streams_like_final(text, None, false);
    assert_eq!(calls.len(), 1);
    // The namespace is stripped as the final tool filter strips it.
    assert_eq!(calls[&0].name, "get_time");
}

#[test]
fn mistral_list_uses_an_id_that_arrives_before_the_name() {
    let text = concat!(
        "[TOOL_CALLS] [{\"id\": \"abc123XYZ\", \"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}, ",
        "{\"name\": \"get_time\", \"arguments\": {\"tz\": \"UTC\"}, \"id\": \"late00001\"}]"
    );
    let calls = assert_streams_like_final(text, None, false);
    assert_eq!(calls[&0].id, "abc123XYZ");
    // An id after the name arrives once the call already started: ignored.
    assert_ne!(calls[&1].id, "late00001");
    assert!(calls[&1].id.starts_with("call_"));
}

#[test]
fn llama3_python_tag_json_streams() {
    let tagged =
        r#"Let me check.<|python_tag|>{"name": "get_weather", "parameters": {"city": "Seoul"}}"#;
    let calls = assert_streams_like_final(tagged, None, false);
    assert_eq!(calls[&0].arguments, r#"{"city": "Seoul"}"#);
}

/// Bare JSON is a call only as the whole reply, which no fragment can
/// confirm: its calls are never streamed, and the final plan sends every
/// one of them under its parsed index (#4084, #4067 for the shapes).
#[test]
fn whole_reply_bare_json_is_sent_by_the_final_plan() {
    for (text, count) in [
        (
            r#"{"name": "get_weather", "parameters": {"city": "Seoul"}}"#,
            1,
        ),
        (r#"{"name": "get_time", "arguments": {"tz": "UTC"}}"#, 1),
        (
            r#"  {"name": "get_time", "parameters": {"tz": "UTC"}}  "#,
            1,
        ),
        (
            r#"[{"name": "get_time", "arguments": {}}, {"name": "get_weather", "arguments": {}}]"#,
            2,
        ),
        (
            r#"<think>r</think>{"name": "get_time", "arguments": {"tz": "UTC"}}"#,
            1,
        ),
    ] {
        let tools = tools();
        let parsed = parse_tool_calls(text, Some(&tools));
        assert_eq!(parsed.tool_calls.len(), count, "{text}");
        for pieces in chunkings(text) {
            let (streamer, events) = feed_pieces(&pieces, &tools, None, false);
            assert!(events.is_empty(), "{pieces:?}: {events:?}");
            let plan = streamer.plan_final(&mut parsed.tool_calls.clone(), "req");
            assert!(plan.orphans.is_empty(), "{pieces:?}");
            let sent: Vec<(usize, Option<usize>)> = plan
                .calls
                .iter()
                .map(|entry| (entry.index, entry.streamed))
                .collect();
            let expected: Vec<(usize, Option<usize>)> = (0..count).map(|i| (i, None)).collect();
            assert_eq!(sent, expected, "{pieces:?}");
        }
    }
}

/// Item 1 of #4084: a leading bare JSON call followed by anything else is
/// not a call to the final parse, so the stream must not have started it.
#[test]
fn a_leading_bare_json_call_with_text_after_it_never_streams() {
    let call = r#"{"name": "get_time", "arguments": {"tz": "UTC"}}"#;
    for rest in [
        " and then prose",
        r#"{"tz": "UTC"}"#,
        "<function=nope>",
        "<function=get_time>",
        r#"<tool_call>{"name": "get_weather", "arguments": {"city": "P"}}</tool_call>"#,
        r#"<function=get_weather>{"city": "P"}</function>"#,
        "</think>\n<tool_call> ",
    ] {
        let text = format!("{call}{rest}");
        assert_no_orphan(&text);
        let tools = tools();
        let parsed = parse_tool_calls(&text, Some(&tools));
        for pieces in chunkings(&text) {
            let (streamer, events) = feed_pieces(&pieces, &tools, None, false);
            for (index, streamed) in collect(&events) {
                let final_call = &parsed.tool_calls[index];
                assert_eq!(
                    (&streamed.name, &streamed.arguments),
                    (&final_call.name, &final_call.arguments),
                    "{pieces:?}"
                );
            }
            let plan = streamer.plan_final(&mut parsed.tool_calls.clone(), "req");
            assert!(
                plan.calls
                    .iter()
                    .all(|entry| entry.streamed.is_none() || entry.remainder.is_some()),
                "{pieces:?}: {plan:?}"
            );
        }
    }
}

#[test]
fn bare_json_without_an_arguments_member_never_starts() {
    let tools = tools();
    let answer = r#"{"name": "get_weather", "description": "a JSON answer"}"#;
    let (_, events) = feed_pieces(&per_char(answer), &tools, None, false);
    assert!(events.is_empty(), "{events:?}");
}

#[test]
fn string_encoded_arguments_are_sent_decoded_in_one_delta() {
    let text =
        r#"<tool_call>{"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}</tool_call>"#;
    let calls = assert_streams_like_final(text, None, false);
    assert_eq!(calls[&0].arguments, r#"{"city": "Paris"}"#);
    assert_eq!(calls[&0].deltas, 1);
}

#[test]
fn arguments_before_the_name_are_held_until_start() {
    let text = r#"<tool_call>{"arguments": {"city": "Rome"}, "name": "get_weather"}</tool_call>"#;
    let calls = assert_streams_like_final(text, None, false);
    assert_eq!(calls[&0].arguments, r#"{"city": "Rome"}"#);
}

#[test]
fn other_formats_produce_no_events() {
    let tools = tools();
    for text in [
        "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
        "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
        "<tool_call><function=get_weather>{\"city\": \"Paris\"}</function></tool_call>",
        // A `[TOOL_CALLS]` after prose is a Mistral call on both paths
        // (#4038, `mistral_calls_after_prose_and_repeated_markers_*`).
    ] {
        let (_, events) = feed_pieces(&per_char(text), &tools, None, false);
        assert!(events.is_empty(), "{text}: {events:?}");
    }
}

#[test]
fn held_input_stays_bounded_on_long_values() {
    let tools = tools();
    let long = "x".repeat(50_000);
    let qwen = format!(
        "<tool_call><function=get_weather><parameter=city>{long}   \n</parameter></function></tool_call>"
    );
    let hermes = format!(
        "<tool_call>{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"{long}\"}}}}</tool_call>"
    );
    for text in [qwen, hermes] {
        let mut streamer = IncrementalToolCallStreamer::new(&tools, None, false);
        let mut sent = String::new();
        for piece in per_char(&text) {
            for event in streamer.feed(piece) {
                if let ToolCallStreamEvent::ArgsDelta { delta, .. } = event {
                    sent.push_str(&delta);
                }
            }
            assert!(
                streamer.pending.len() <= 32,
                "held {}",
                streamer.pending.len()
            );
        }
        let parsed = parse_tool_calls(&text, Some(&tools));
        assert_eq!(sent, parsed.tool_calls[0].arguments);
    }
}

#[test]
fn plan_final_reuses_ids_and_sends_the_unsent_rest() {
    let tools = tools();
    // Truncated mid-value: the final parse still yields the call.
    let text = "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar";
    let (streamer, events) = feed_pieces(&per_char(text), &tools, None, false);
    let streamed = collect(&events);
    let mut parsed = parse_tool_calls(text, Some(&tools));
    let plan = streamer.plan_final(&mut parsed.tool_calls, "req-1");
    assert_eq!(plan.calls.len(), 1);
    assert_eq!(plan.calls[0].streamed, Some(0));
    assert_eq!(
        parsed.tool_calls[0].id.as_deref(),
        Some(streamed[&0].id.as_str())
    );
    let rest = plan.calls[0].remainder.clone().expect("prefix agrees");
    assert_eq!(
        format!("{}{rest}", streamed[&0].arguments),
        r#"{"city":"Par"}"#
    );
    assert!(plan.orphans.is_empty());
}

#[test]
fn plan_final_reports_a_disagreeing_stream() {
    let tools = tools();
    let (streamer, _) = feed_pieces(&per_char(HERMES), &tools, None, false);
    let mut parsed = parse_tool_calls(HERMES, Some(&tools));
    parsed.tool_calls[0].arguments = r#"{"city":"Lyon"}"#.to_string();
    let plan = streamer.plan_final(&mut parsed.tool_calls, "req-2");
    assert_eq!(plan.calls[0].remainder, None);

    // A name mismatch moves the parsed call to a fresh index.
    let mut parsed = parse_tool_calls(HERMES, Some(&tools));
    parsed.tool_calls[0].name = "get_time".to_string();
    let plan = streamer.plan_final(&mut parsed.tool_calls, "req-3");
    assert_eq!(plan.calls[0].streamed, None);
    assert_eq!(plan.calls[0].index, 1);
    assert_eq!(plan.orphans, vec![0]);

    // No parsed call at all: the streamed call is an orphan.
    let plan = streamer.plan_final(&mut [], "req-4");
    assert!(plan.calls.is_empty());
    assert_eq!(plan.orphans, vec![0]);
}

#[test]
fn raw_string_predicate_matches_coerce_xml_param() {
    use crate::server::tool_calls::formats::{coerce_xml_param, xml_param_keeps_raw_string};
    let schemas = [
        json!({"type": "string"}),
        json!({"type": ["string"]}),
        json!({"type": "STRING"}),
        json!({"type": ["string", "null"]}),
        json!({"type": "string", "enum": ["a"]}),
        json!({"anyOf": [{"type": "string"}]}),
        json!({"type": "integer"}),
        json!({}),
    ];
    for schema in &schemas {
        if xml_param_keeps_raw_string(Some(schema)) {
            for raw in ["null", "true", "12", "[1]", "{\"a\":1}", "text", "yes"] {
                assert_eq!(
                    coerce_xml_param(
                        raw,
                        Some(schema),
                        crate::server::tool_calls::formats::UntypedPolicy::KeepText
                    ),
                    serde_json::Value::String(raw.to_string()),
                    "{schema} / {raw}"
                );
            }
        }
    }
    assert!(xml_param_keeps_raw_string(Some(&schemas[0])));
    assert!(!xml_param_keeps_raw_string(Some(&schemas[3])));
    assert!(!xml_param_keeps_raw_string(None));
}

#[test]
fn two_qwen3_coder_calls_each_stream_in_order() {
    let second = "<tool_call>\n<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>\n</tool_call>";
    let text = format!("{QWEN}\n{second}");
    let calls = assert_streams_like_final(&text, None, false);
    assert_eq!(calls.len(), 2, "{calls:?}");
    assert_eq!(calls[&0].name, "get_weather");
    assert_eq!(calls[&1].name, "get_time");
    assert_eq!(calls[&1].arguments, r#"{"tz":"UTC"}"#);
}

/// Visible non-ASCII text used to slice mid-character in `step_outer`.
#[test]
fn non_ascii_prose_before_a_hermes_call_streams_without_panicking() {
    let text = "날씨를 확인할게요. <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"서울\"}}\n</tool_call>";
    assert_streams_like_final(text, None, false);
}

#[test]
fn non_ascii_qwen_string_value_keeps_the_trim_rule() {
    let text = "확인 <tool_call>\n<function=get_weather>\n<parameter=city>\n서울 특별시  \n</parameter>\n</function>\n</tool_call>";
    assert_streams_like_final(text, None, false);
}

#[test]
fn non_ascii_mistral_arguments_stream_like_final() {
    let text = "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"서울\"}";
    assert_streams_like_final(text, None, false);
}

/// Malformed output: every chunking feeds without panicking, and every
/// started call is either confirmed by the final parse or an orphan.
fn assert_feeds_and_plans(text: &str) {
    let tools = tools();
    for pieces in chunkings(text) {
        let (streamer, _) = feed_pieces(&pieces, &tools, None, false);
        let mut parsed = parse_tool_calls(text, Some(&tools)).tool_calls;
        let plan = streamer.plan_final(&mut parsed, "req");
        let confirmed = plan.calls.iter().filter(|c| c.streamed.is_some()).count();
        assert_eq!(
            confirmed + plan.orphans.len(),
            streamer.calls().len(),
            "{text:?}"
        );
    }
}

/// A non-ASCII byte the object walker rejects used to be consumed alone,
/// leaving the next step mid-character.
#[test]
fn non_ascii_byte_rejected_by_the_object_walker_does_not_panic() {
    for text in [
        "<tool_call>{\"name\": \"get_weather\", \"arguments\"🎉: {}}</tool_call>",
        "<tool_call>{é\"name\": \"get_weather\"}</tool_call> <tool_call>{\"name\": \"get_weather\", \"arguments\": {}}</tool_call>",
        "[{\"name\": \"get_weather\"日, \"parameters\": {}}]",
    ] {
        assert_feeds_and_plans(text);
    }
}

/// A Mistral bracket value starting with a multi-byte scalar used to be
/// consumed one byte in.
#[test]
fn non_ascii_mistral_scalar_value_does_not_panic() {
    for text in [
        "[TOOL_CALLS]get_weather[ARGS]日{\"city\": \"x\"}",
        "[TOOL_CALLS]get_weather[ARGS]é get_time[ARGS]{\"tz\": \"UTC\"}",
    ] {
        assert_feeds_and_plans(text);
    }
}

/// A panic inside a fragment is contained: its events are dropped, what was
/// already sent is kept, the streamer stops, and the final plan sends the
/// unsent rest of the started call.
#[test]
fn a_panicking_fragment_disables_the_streamer_and_keeps_the_plan_consistent() {
    let tools = tools();
    let mut streamer = IncrementalToolCallStreamer::new(&tools, None, false);
    let head = "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\"";
    let sent_events = streamer.feed(head);
    let sent = collect(&sent_events)[&0].arguments.clone();
    let lost = streamer.contained(|st| {
        st.feed_inner(": \"Paris\"", 0);
        panic!("injected");
    });
    assert!(lost.is_empty());
    assert_eq!(streamer.calls().len(), 1);
    assert_eq!(
        streamer.calls()[0].sent,
        sent,
        "rolled back to what was sent"
    );
    assert!(streamer.feed("}}</tool_call>").is_empty(), "stopped");

    let text = format!("{head}: \"Paris\"}}}}</tool_call>");
    let mut parsed = parse_tool_calls(&text, Some(&tools)).tool_calls;
    let plan = streamer.plan_final(&mut parsed, "req");
    let rest = plan.calls[0]
        .remainder
        .as_deref()
        .expect("sent is a prefix");
    assert_eq!(format!("{sent}{rest}"), parsed[0].arguments);
}

/// #4454: the log says what panicked, on one line even when the message quotes
/// model output with a newline. The client gets none of it, and the calls the
/// streamer had not started still come from the final parse.
#[test]
fn a_contained_panic_is_logged_with_its_message_and_not_returned() {
    let tools = tools();
    let mut streamer = IncrementalToolCallStreamer::new(&tools, None, false);
    let first = "<tool_call>{\"name\": \"get_weather\", \"arguments\": {}}</tool_call>";
    let second = "<tool_call>{\"name\": \"get_time\", \"arguments\": {}}</tool_call>";
    streamer.feed(first);
    assert_eq!(streamer.calls().len(), 1);

    let capture = LogCapture::new();
    let mut events = capture.run(|| {
        streamer.contained(|st| {
            st.feed_inner(second, 0);
            panic!("{MARKER}\nin `{second}`");
        })
    });
    events.extend(streamer.feed(second));
    assert!(events.is_empty(), "{events:?}");

    capture.assert_one_error_line(MARKER);
    let log = capture.text();
    for part in ["mlxcel::tool_calls", "streamed_calls=1", "get_time"] {
        assert!(log.contains(part), "{part} missing: {log}");
    }

    let mut parsed = parse_tool_calls(&format!("{first}{second}"), Some(&tools)).tool_calls;
    let plan = streamer.plan_final(&mut parsed, "req");
    assert!(plan.orphans.is_empty());
    assert_eq!(plan.calls.len(), 2);
    assert!(plan.calls[0].streamed.is_some());
    assert!(plan.calls[1].streamed.is_none(), "sent by the final parse");
    assert_eq!(parsed[1].name, "get_time");
}

/// A tool name comes from the request or the model, so its newline must not
/// start a new log line either (#4454).
#[test]
fn a_tool_name_with_a_newline_stays_on_one_log_line() {
    let name = "get\nweather";
    let tools = vec![tool(name, json!({"type": "object"}))];
    let mut streamer = IncrementalToolCallStreamer::new(&tools, None, false);
    streamer.feed("<tool_call>{\"name\": \"get\\nweather\", \"arguments\": {");
    assert_eq!(streamer.calls()[0].name, name);

    let capture = LogCapture::new();
    let plan = capture.run(|| streamer.plan_final(&mut Vec::new(), "req"));
    assert_eq!(plan.orphans, [0]);
    let log = capture.text();
    assert_eq!(log.lines().count(), 1, "{log}");
    assert!(log.contains(r"get\nweather"), "{log}");
}

/// The parser's rejection warning quotes a name the model wrote (#4454).
#[test]
fn a_rejected_tool_name_with_a_newline_stays_on_one_log_line() {
    let text = "<tool_call>{\"name\": \"no\\nsuch\", \"arguments\": {}}</tool_call>";
    let capture = LogCapture::new();
    let result = capture.run(|| parse_tool_calls(text, Some(&tools())));
    assert!(result.tool_calls.is_empty());
    let log = capture.text();
    assert_eq!(log.lines().count(), 1, "{log}");
    assert!(log.contains(r"no\nsuch"), "{log}");
}

/// #3209 item c: a `nullable: true` string may coerce to JSON null, so the
/// streamer holds it and sends it whole instead of streaming the text `null`.
#[test]
fn qwen3_coder_nullable_string_is_held_not_streamed() {
    let tools = vec![tool(
        "note_it",
        json!({"type": "object", "properties": {
            "note": {"type": "string", "nullable": true}
        }}),
    )];
    let text = "<tool_call>\n<function=note_it>\n<parameter=note>\nnull\n</parameter>\n</function>\n</tool_call>";
    let parsed = parse_tool_calls(text, Some(&tools));
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].arguments, r#"{"note":null}"#);
    for pieces in chunkings(text) {
        let (_, events) = feed_pieces(&pieces, &tools, None, false);
        let calls = collect(&events);
        let call = calls.get(&0).expect("the call streams");
        assert_eq!(call.name, "note_it");
        assert_eq!(call.arguments, r#"{"note":null}"#, "chunking {pieces:?}");
    }
}

/// #3209 item b: a call inside a reasoning block is never streamed while it is
/// generated, including the tail call of an unclosed block that the final
/// parse executes (the final emission sends it).
#[test]
fn tail_call_in_unclosed_reasoning_is_left_to_the_final_emission() {
    let tools = tools();
    let call = r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Warsaw"}}</tool_call>"#;
    for (text, primed) in [
        (format!("<think>need weather{call}"), false),
        (format!("need weather{call}\n"), true),
    ] {
        let parsed =
            crate::server::tool_calls::parse_tool_calls_with_context(&text, Some(&tools), primed);
        assert_eq!(parsed.tool_calls.len(), 1, "{text:?}");
        for pieces in chunkings(&text) {
            let (_, events) = feed_pieces(&pieces, &tools, None, primed);
            assert!(events.is_empty(), "{text:?} streamed {events:?}");
        }
    }
}

// ============================================================
// DeepSeek-V4 DSML (#3205)
// ============================================================

/// The issue's two-invoke example, with the model's prose and the newline
/// after `</think>` DeepSeek-V4 writes before a call.
const DSML: &str = "Let me check.\n\n<｜DSML｜tool_calls>
<｜DSML｜invoke name=\"get_weather\">
<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>
<｜DSML｜parameter name=\"days\" string=\"false\">3</｜DSML｜parameter>
</｜DSML｜invoke>
<｜DSML｜invoke name=\"get_time\">
<｜DSML｜parameter name=\"tz\" string=\"true\">Europe/Paris</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜tool_calls>";

fn fixed_chunks(text: &str, width: usize) -> Vec<&str> {
    let bounds: Vec<usize> = text
        .char_indices()
        .map(|(i, _)| i)
        .chain([text.len()])
        .collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < bounds.len() {
        let j = (i + width).min(bounds.len() - 1);
        out.push(&text[bounds[i]..bounds[j]]);
        i = j;
    }
    out
}

/// The upstream `test_deepseek_streamed_tool_calls` shape: chunk sizes 1 and
/// 17, fragments concatenating to the final `arguments`, and the streamed id
/// kept by the final emission.
#[test]
fn dsml_streams_arguments() {
    let tools = tools();
    for width in [1usize, 17] {
        let pieces = fixed_chunks(DSML, width);
        assert_eq!(pieces.concat(), DSML);
        let (streamer, events) = feed_pieces(&pieces, &tools, None, false);
        let streamed = collect(&events);
        let mut parsed = parse_tool_calls(DSML, Some(&tools));
        assert_eq!(
            parsed.format,
            Some(crate::server::tool_calls::ToolCallFormat::DeepSeekV4)
        );
        assert_eq!(streamed.len(), 2, "width {width}: {events:?}");
        assert_eq!(streamed[&0].name, "get_weather");
        assert_eq!(streamed[&0].arguments, r#"{"city":"Paris","days":3}"#);
        assert_eq!(streamed[&1].name, "get_time");
        assert_eq!(streamed[&1].arguments, r#"{"tz":"Europe/Paris"}"#);
        // A `string="true"` value streams as it is generated: fed one
        // character at a time, `Paris` arrives in one delta per character
        // (after `{` and `"city":"`, before `"`, the `days` member and `}`).
        if width == 1 {
            assert_eq!(streamed[&0].deltas, 10, "{events:?}");
        }
        let plan = streamer.plan_final(&mut parsed.tool_calls, "req-dsml");
        assert!(plan.orphans.is_empty());
        for (index, entry) in plan.calls.iter().enumerate() {
            assert_eq!(entry.streamed, Some(index));
            assert_eq!(entry.remainder.as_deref(), Some(""));
            assert_eq!(
                parsed.tool_calls[index].id.as_deref(),
                Some(streamed[&index].id.as_str())
            );
        }
    }
    assert_streams_like_final(DSML, None, false);
}

/// A marker split at every character boundary between two fragments streams
/// the same calls as the whole text.
#[test]
fn dsml_split_at_every_boundary_streams_like_final() {
    let tools = tools();
    let parsed = parse_tool_calls(DSML, Some(&tools));
    for (at, _) in DSML.char_indices().skip(1) {
        let (_, events) = feed_pieces(&[&DSML[..at], &DSML[at..]], &tools, None, false);
        let calls = collect(&events);
        assert_eq!(calls.len(), 2, "split at {at}");
        for (index, call) in &calls {
            assert_eq!(
                call.arguments, parsed.tool_calls[*index].arguments,
                "split at {at}"
            );
        }
    }
}

#[test]
fn dsml_values_stream_like_final() {
    for text in [
        // Verbatim string with surrounding whitespace, quotes and a newline.
        "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_weather\"><｜DSML｜parameter name=\"city\" string=\"true\">  \"New\"\nYork </｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
        // No string attribute (JSON), raw fallback, nested JSON, non-ASCII.
        "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"days\">7</｜DSML｜parameter>\n<｜DSML｜parameter name=\"city\" string=\"false\">東京</｜DSML｜parameter>\n<｜DSML｜parameter name=\"extra\" string=\"false\">{\"a\": [1, {\"b\": null}]}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
        // Tolerated whitespace inside the tags; an invoke with no parameters.
        "<｜DSML｜tool_calls><｜DSML｜invoke\n name=\"get_time\" ></｜DSML｜invoke><｜DSML｜invoke name=\"get_weather\"><｜DSML｜parameter\tname=\"city\"\n string=\"true\" >Zoë 🌧</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
        // A malformed header is skipped by both, and the next invoke still counts.
        "<｜DSML｜tool_calls><｜DSML｜invoke name=get_time></｜DSML｜invoke><｜DSML｜invoke name=\"get_time\"><｜DSML｜parameter name=\"tz\" string=\"maybe\">x</｜DSML｜parameter><｜DSML｜parameter name=\"tz\" string=\"true\">UTC</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
        // An unclosed block: the complete invoke still streams and parses.
        "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_time\"><｜DSML｜parameter name=\"tz\" string=\"true\">UTC</｜DSML｜parameter></｜DSML｜invoke>",
    ] {
        let calls = assert_streams_like_final(text, None, false);
        assert!(!calls.is_empty(), "{text}");
    }
}

#[test]
fn dsml_unknown_tools_take_no_index_and_thinking_is_not_streamed() {
    let unknown = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"nope\"><｜DSML｜parameter name=\"x\" string=\"true\">1</｜DSML｜parameter></｜DSML｜invoke><｜DSML｜invoke name=\"get_time\"><｜DSML｜parameter name=\"tz\" string=\"true\">UTC</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>";
    let calls = assert_streams_like_final(unknown, None, false);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[&0].name, "get_time");

    let tools = tools();
    let in_thinking = format!("<think>maybe {DSML} later</think>The answer.");
    let (_, events) = feed_pieces(&per_char(&in_thinking), &tools, None, false);
    assert!(events.is_empty(), "{events:?}");
    // DeepSeek-V4's thinking prompt primes `<think>`: nothing streams until
    // the model closes it.
    let primed = format!("Reasoning about {DSML}</think>\n\n{DSML}");
    let (_, events) = feed_pieces(&per_char(&primed), &tools, None, true);
    assert_eq!(collect(&events).len(), 2);
}

#[test]
fn dsml_malformed_output_feeds_and_plans() {
    for text in [
        // Repeated parameter: the final parse drops the invoke.
        "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_time\"><｜DSML｜parameter name=\"tz\" string=\"true\">A</｜DSML｜parameter><｜DSML｜parameter name=\"tz\" string=\"true\">B</｜DSML｜parameter></｜DSML｜invoke><｜DSML｜invoke name=\"get_weather\"></｜DSML｜invoke></｜DSML｜tool_calls>",
        // Invoke cut off by the block close, then by the end of the stream.
        "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_time\"><｜DSML｜parameter name=\"tz\" string=\"true\">UT</｜DSML｜tool_calls>",
        "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_time\"><｜DSML｜parameter name=\"tz\" string=\"true\">UT",
        // Parameter cut off by the invoke close.
        "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_weather\"><｜DSML｜parameter name=\"city\" string=\"true\">Par</｜DSML｜invoke></｜DSML｜tool_calls>",
        "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_weather\"><｜DSML｜parameter name=\"days\">3</｜DSML｜invoke></｜DSML｜tool_calls>",
        // Header never completes.
        "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_weather",
    ] {
        assert_feeds_and_plans(text);
    }
}

#[test]
fn dsml_held_input_stays_bounded() {
    let tools = tools();
    let long = "x".repeat(50_000);
    for text in [
        format!(
            "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_weather\"><｜DSML｜parameter name=\"city\" string=\"true\">{long}</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"
        ),
        format!(
            "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_weather\"><｜DSML｜parameter name=\"city\">\"{long}\"</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"
        ),
    ] {
        let mut streamer = IncrementalToolCallStreamer::new(&tools, None, false);
        let mut sent = String::new();
        for piece in per_char(&text) {
            for event in streamer.feed(piece) {
                if let ToolCallStreamEvent::ArgsDelta { delta, .. } = event {
                    sent.push_str(&delta);
                }
            }
            assert!(
                streamer.pending.len() <= 32,
                "held {}",
                streamer.pending.len()
            );
        }
        let parsed = parse_tool_calls(&text, Some(&tools));
        assert_eq!(sent, parsed.tool_calls[0].arguments);
    }
    // A header that never decides is dropped past `MAX_NAME_BYTES`.
    let endless = format!("<｜DSML｜tool_calls><｜DSML｜invoke name=\"{long}");
    let mut streamer = IncrementalToolCallStreamer::new(&tools, None, false);
    for piece in per_char(&endless) {
        streamer.feed(piece);
        assert!(streamer.pending.len() <= super::MAX_NAME_BYTES + 32);
    }
}

#[test]
fn dsml_call_limit_spans_blocks_and_keeps_prose() {
    use crate::server::tool_calls::deepseek_v4::{
        DSML_BLOCK_CLOSE, DSML_BLOCK_OPEN, DSML_MAX_CALLS,
    };
    let tools = tools();
    let weather = "<｜DSML｜invoke name=\"get_weather\"></｜DSML｜invoke>";
    let time = "<｜DSML｜invoke name=\"get_time\"></｜DSML｜invoke>";
    let first = weather.repeat(DSML_MAX_CALLS - 1);
    for extra in ["", weather] {
        let text = format!(
            "before{DSML_BLOCK_OPEN}{first}{DSML_BLOCK_CLOSE}between{DSML_BLOCK_OPEN}{time}{extra}{DSML_BLOCK_CLOSE}after"
        );
        let parsed = parse_tool_calls(&text, Some(&tools));
        assert_eq!(parsed.content, "beforebetweenafter");
        assert_eq!(parsed.tool_calls.len(), DSML_MAX_CALLS);
        let (_, events) = feed_pieces(&fixed_chunks(&text, 17), &tools, None, false);
        let calls = collect(&events);
        assert_eq!(calls.len(), DSML_MAX_CALLS);
        for (i, call) in parsed.tool_calls.iter().enumerate() {
            let name = if i == DSML_MAX_CALLS - 1 {
                "get_time"
            } else {
                "get_weather"
            };
            assert_eq!(call.name, name);
            assert_eq!(calls[&i].name, name);
            assert_eq!(call.arguments, "{}");
            assert_eq!(calls[&i].arguments, "{}");
        }
    }
}

#[test]
fn dsml_input_limit_counts_visible_bytes_across_fragments() {
    use crate::server::tool_calls::deepseek_v4::{
        DSML_BLOCK_CLOSE, DSML_BLOCK_OPEN, DSML_MAX_INPUT_BYTES,
    };
    let tools = tools();
    let time = "<｜DSML｜invoke name=\"get_time\"><｜DSML｜parameter name=\"n\">2</｜DSML｜parameter></｜DSML｜invoke>";
    let first = format!(
        "before{DSML_BLOCK_OPEN}<｜DSML｜invoke name=\"get_weather\"></｜DSML｜invoke>{DSML_BLOCK_CLOSE}雪"
    );
    for extra in [0, 1] {
        let padding = " ".repeat(
            DSML_MAX_INPUT_BYTES + extra - first.len() - DSML_BLOCK_OPEN.len() - time.len(),
        );
        let pieces = [
            "<think>ignored</think>  ",
            &first,
            &padding,
            DSML_BLOCK_OPEN,
            time,
            DSML_BLOCK_CLOSE,
            "after",
            DSML_BLOCK_OPEN,
            time,
            DSML_BLOCK_CLOSE,
            "!",
        ];
        let text = pieces.concat();
        let parsed = parse_tool_calls(&text, Some(&tools));
        assert_eq!(parsed.content, format!("before雪{padding}after!"));
        let expected = if extra == 0 { 2 } else { 1 };
        assert_eq!(parsed.tool_calls.len(), expected);
        for fragments in [pieces.to_vec(), vec![text.as_str()]] {
            let (_, events) = feed_pieces(&fragments, &tools, None, false);
            let calls = collect(&events);
            assert_eq!(calls.len(), expected);
            assert_eq!(calls[&0].name, "get_weather");
            assert_eq!(calls[&0].arguments, "{}");
            if expected == 2 {
                assert_eq!(calls[&1].name, "get_time");
                assert_eq!(calls[&1].arguments, r#"{"n":2}"#);
            }
        }
    }
}

/// A string value that crosses the argument cap ends the final parser's read
/// of that invoke, so a repeated parameter name after it must not make the
/// streamer discard a call the final parse keeps (which would shift the
/// parsed call to a fresh index and orphan the streamed one).
#[test]
fn dsml_repeat_after_argument_cap_keeps_the_call_index() {
    use crate::server::tool_calls::deepseek_v4::DSML_MAX_ARGUMENT_BYTES;
    let tools = tools();
    let long = "x".repeat(DSML_MAX_ARGUMENT_BYTES + 1);
    let text = format!(
        "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_weather\"><｜DSML｜parameter name=\"city\" string=\"true\">{long}</｜DSML｜parameter><｜DSML｜parameter name=\"tz\" string=\"true\">a</｜DSML｜parameter><｜DSML｜parameter name=\"tz\" string=\"true\">b</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"
    );
    let mut parsed = parse_tool_calls(&text, Some(&tools));
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].arguments, "{}");
    for width in [1usize, 4096] {
        let (streamer, events) = feed_pieces(&fixed_chunks(&text, width), &tools, None, false);
        let calls = collect(&events);
        assert_eq!(calls.len(), 1, "width {width}");
        assert_eq!(calls[&0].name, "get_weather");
        let plan = streamer.plan_final(&mut parsed.tool_calls, "req-dsml-cap");
        assert!(plan.orphans.is_empty(), "width {width}: {plan:?}");
        assert_eq!(plan.calls.len(), 1);
        assert_eq!(plan.calls[0].index, 0, "width {width}: {plan:?}");
        assert_eq!(plan.calls[0].streamed, Some(0));
    }
}

/// A bare Qwen3-Coder block, without the `<tool_call>` wrapper, streams like
/// a wrapped one, and so does a second function inside one wrapper (#3959).
#[test]
fn bare_qwen3_coder_blocks_stream_like_the_final_parse() {
    let bare = "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>";
    let calls = assert_streams_like_final(&format!("Checking.\n{bare}\nDone."), None, false);
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert_eq!(calls[&0].arguments, r#"{"city":"Paris"}"#);

    let text =
        format!("{bare}\n<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>");
    let calls = assert_streams_like_final(&text, None, false);
    assert_eq!(calls.len(), 2, "{calls:?}");
    assert_eq!(calls[&1].name, "get_time");

    let text = "<tool_call>\n<function=get_weather>\n</function>\n<function=get_time>\n</function>\n</tool_call>";
    let calls = assert_streams_like_final(text, None, false);
    assert_eq!(calls.len(), 2, "{calls:?}");
}

/// A first call whose body is not Qwen XML belongs to Functionary v3.1 in
/// the final parse, so nothing streams for it.
#[test]
fn a_first_bare_block_functionary_claims_never_streams() {
    for text in [
        "<function=get_weather>\nhello\n</function>",
        "Use <function=get_weather> tags.",
    ] {
        let calls = assert_streams_like_final(text, None, false);
        assert!(calls.is_empty(), "{text:?}: {calls:?}");
    }
}

/// A first `<tool_call>` whose body is not `<function=` gives the reply to
/// `try_hermes` (or GLM-4.7 / MiniMax M2) in the final parse, even when its
/// call is invalid or names an unknown tool, so a later Qwen3-Coder block,
/// bare or wrapped, adds no call and must not stream one.
#[test]
fn a_first_non_function_wrapper_keeps_later_qwen_blocks_from_streaming() {
    let qwen = "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>";
    for first in [
        r#"<tool_call>{"name": "unknown_tool", "arguments": {}}</tool_call>"#,
        "<tool_call>not json</tool_call>",
    ] {
        for later in [
            qwen.to_string(),
            format!("<tool_call>\n{qwen}\n</tool_call>"),
        ] {
            let text = format!("{first}\n{later}");
            let calls = assert_streams_like_final(&text, None, false);
            assert!(calls.is_empty(), "{text:?}: {calls:?}");
        }
    }
}

/// Under Qwen4 tool-call provenance a spelled bare `<function=` block is
/// literal text, not a call, so the streamer opens nothing for it, while a
/// structural `<tool_call>` wrapper in the same reply still streams.
#[test]
fn provenance_keeps_a_bare_function_block_from_streaming() {
    let tools = tools();
    let bare = "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>";
    for pieces in chunkings(bare) {
        let mut streamer = IncrementalToolCallStreamer::new(&tools, None, false);
        streamer.set_literal_tool_calls(true);
        let mut events = Vec::new();
        for piece in &pieces {
            events.extend(streamer.feed(piece));
        }
        assert!(collect(&events).is_empty(), "{pieces:?}: {events:?}");
    }
    // Without provenance the same text streams one call.
    assert_eq!(assert_streams_like_final(bare, None, false).len(), 1);
}

/// A hermes-claimed reply streams no later Qwen block, and a Qwen3-Coder
/// call that came first keeps streaming later bare blocks.
#[test]
fn a_qwen_first_reply_keeps_streaming_later_bare_blocks() {
    let bare = "<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>";
    let text = format!("<tool_call>\n<function=get_weather>\n</function>\n</tool_call>\n{bare}");
    let calls = assert_streams_like_final(&text, None, false);
    assert_eq!(calls.len(), 2, "{calls:?}");
    assert_eq!(calls[&1].name, "get_time");
}

/// A call of a family this streamer does not stream (Gemma 4, MiniMax M2 and
/// M3, Kimi K2) claims the reply in the final parse ahead of Qwen3-Coder, so
/// a later bare block streams no deltas and the final plan has nothing to
/// re-send under a new index (#3968). The same holds for a Hermes call
/// after a bare Qwen3-Coder block, which owns the reply.
#[test]
fn an_unstreamed_family_call_keeps_later_bare_blocks_from_streaming() {
    let bare = "<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>";
    for first in [
        "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
        "<|tool_call>call:unknown_tool{}<tool_call|>",
        "<minimax:tool_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">Paris</parameter>\n</invoke>\n</minimax:tool_call>",
        "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">\n]<]minimax[>[<city>Paris]<]minimax[>[</city>\n]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_calls_section_end|>",
    ] {
        let text = format!("{first}\n{bare}");
        let parsed = parse_tool_calls(&text, Some(&tools()));
        assert!(
            parsed.tool_calls.iter().all(|call| call.name != "get_time"),
            "{text:?}: {parsed:?}"
        );
        for pieces in chunkings(&text) {
            let (_, events) = feed_pieces(&pieces, &tools(), None, false);
            assert!(collect(&events).is_empty(), "{pieces:?}: {events:?}");
        }
    }
    let unknown = "<function=unknown_tool>\n<parameter=x>\n1\n</parameter>\n</function>";
    let hermes =
        r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>"#;
    let text = format!("{unknown}\n{hermes}");
    assert!(
        parse_tool_calls(&text, Some(&tools()))
            .tool_calls
            .is_empty()
    );
    for pieces in chunkings(&text) {
        let (_, events) = feed_pieces(&pieces, &tools(), None, false);
        assert!(collect(&events).is_empty(), "{pieces:?}: {events:?}");
    }
}

/// A `<function=NAME>` mention in prose before a Hermes call: the final parse
/// keeps the Hermes call (#3968). The incremental stream stops at the
/// mention's non-XML body, as it did before, so the final plan sends that
/// call once under index 0 and reports no orphan.
#[test]
fn a_function_tag_mention_before_a_hermes_call_leaves_no_orphan() {
    let hermes =
        r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>"#;
    for mention in [
        "Use <function=NAME> tags.",
        "I will use <function=get_weather> for this.",
    ] {
        let text = format!("{mention}\n{hermes}");
        let parsed = parse_tool_calls(&text, Some(&tools()));
        assert_eq!(parsed.tool_calls.len(), 1, "{text:?}: {parsed:?}");
        for pieces in chunkings(&text) {
            let (streamer, events) = feed_pieces(&pieces, &tools(), None, false);
            assert!(collect(&events).is_empty(), "{pieces:?}: {events:?}");
            let plan = streamer.plan_final(&mut parsed.tool_calls.clone(), "req");
            assert_eq!(plan.calls.len(), 1, "{pieces:?}");
            assert_eq!(plan.calls[0].index, 0, "{pieces:?}");
            assert!(plan.orphans.is_empty(), "{pieces:?}");
        }
    }
}

/// Feed `text` under every chunking and require that every streamed call is
/// the parsed call at its index and that the final plan reports no orphan:
/// the stream never hands a client a call the final parse drops.
fn assert_no_orphan(text: &str) -> usize {
    let tools = tools();
    let parsed = parse_tool_calls(text, Some(&tools));
    let mut streamed = 0;
    for pieces in chunkings(text) {
        let (streamer, events) = feed_pieces(&pieces, &tools, None, false);
        let calls = collect(&events);
        for (index, call) in &calls {
            let final_call = parsed
                .tool_calls
                .get(*index)
                .unwrap_or_else(|| panic!("{pieces:?}: streamed {index} not in {parsed:?}"));
            assert_eq!(call.name, final_call.name, "{pieces:?}");
            assert_eq!(call.arguments, final_call.arguments, "{pieces:?}");
        }
        let plan = streamer.plan_final(&mut parsed.tool_calls.clone(), "req");
        assert!(plan.orphans.is_empty(), "{pieces:?}: {:?}", plan.orphans);
        streamed = calls.len();
    }
    streamed
}

/// A first `<tool_call>` wrapping `<function=` keeps the reply when a
/// MiniMax M2 invoke, block or wrapped invoke follows: the streamed call is
/// the one the final parse returns, never an orphan (#3973 security review).
#[test]
fn a_wrapped_function_call_keeps_the_reply_from_a_later_invoke() {
    let inv = r#"<invoke name="get_weather"><parameter name="city">P</parameter></invoke>"#;
    // The streamer streams the wrapped Qwen3-Coder call; the wrapped
    // Functionary call is sent by the final plan.
    for (first, streams) in [
        (
            "<tool_call><function=get_time><parameter=tz>UTC</parameter></function></tool_call>",
            1,
        ),
        (
            r#"<tool_call><function=get_time>{"tz": "UTC"}</function></tool_call>"#,
            0,
        ),
    ] {
        for later in [
            inv.to_string(),
            format!("<minimax:tool_call>{inv}</minimax:tool_call>"),
            format!("<tool_call>{inv}</tool_call>"),
            r#"<invoke name="other"></invoke>"#.to_string(),
            "<invoke name=NAME>".to_string(),
        ] {
            for text in [format!("A {first} B {later} C"), format!("{first}{later}")] {
                let parsed = parse_tool_calls(&text, Some(&tools()));
                assert_eq!(parsed.tool_calls.len(), 1, "{text:?}: {parsed:?}");
                assert_eq!(parsed.tool_calls[0].name, "get_time", "{text:?}");
                assert_eq!(assert_no_orphan(&text), streams, "{text:?}");
            }
        }
    }
}

/// A reply's first bare `<function=` opener still undecided after the
/// decision window is text to the final parse, so the stream holds it until
/// the window decides and never streams it (#3968).
#[test]
fn a_first_bare_opener_undecided_past_the_window_never_streams() {
    let ws = " ".repeat(300);
    for text in [
        format!("<function=get_time>{ws}<parameter=tz>UTC</parameter></function>"),
        format!("<function=get_time{ws}<parameter=tz>UTC</parameter></function>"),
    ] {
        assert!(
            parse_tool_calls(&text, Some(&tools()))
                .tool_calls
                .is_empty(),
            "{text:?}"
        );
        assert_eq!(assert_no_orphan(&text), 0, "{text:?}");
    }
    // Inside the window the same block decides as Qwen XML and streams.
    let ws = " ".repeat(100);
    let text = format!("<function=get_time>{ws}<parameter=tz>UTC</parameter></function>");
    assert_eq!(assert_no_orphan(&text), 1);
}

/// Only a Granite `<response>` that wraps a JSON `<tool_call>` is Granite
/// markup (#3973). Any other `<response>` is text, so a bare block after it
/// is still the reply's first call: it streams, and the Hermes call after it
/// is dropped by the final parse and never streams.
#[test]
fn a_granite_response_that_wraps_no_call_leaves_a_bare_block_first() {
    let bare = "<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>";
    let hermes =
        r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>"#;
    for lead in [
        "<response>ok</response>\n",
        "<response>\n",
        "<\u{ff5c}DSML\u{ff5c}tool_calls><response></\u{ff5c}DSML\u{ff5c}tool_calls> ",
        "<respo<think>x</think>nse> ",
    ] {
        let text = format!("{lead}{bare}\n{hermes}");
        let parsed = parse_tool_calls(&text, Some(&tools()));
        assert_eq!(parsed.tool_calls.len(), 1, "{text:?}: {parsed:?}");
        assert_eq!(parsed.tool_calls[0].name, "get_time", "{text:?}");
        assert_eq!(assert_no_orphan(&text), 1, "{text:?}");
    }
}

/// A Granite wrapper's Hermes calls stream as they do without the wrapper,
/// and match the final calls (#3973).
#[test]
fn granite_wrapped_calls_stream_like_the_final_parse() {
    let call = r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>"#;
    for text in [
        format!("<response>{call}</response>"),
        format!("Sure.\n<response>\n{call}\n{call}\n</response> Done."),
    ] {
        let parsed = parse_tool_calls(&text, Some(&tools()));
        assert!(parsed.has_tool_calls(), "{text:?}");
        assert_eq!(assert_no_orphan(&text), parsed.tool_calls.len(), "{text:?}");
    }
}

/// A first MiniMax M2 `<invoke name=` (bare, or as a first `<tool_call>`
/// body) owns the reply in the final parse, so a later Hermes call is
/// dropped there and never streams (#3973).
#[test]
fn a_first_minimax_invoke_keeps_a_later_hermes_call_from_streaming() {
    let invoke = r#"<invoke name="get_weather"><parameter name="city">Paris</parameter></invoke>"#;
    let hermes = r#"<tool_call>{"name": "get_time", "arguments": {"tz": "UTC"}}</tool_call>"#;
    for text in [
        format!("{invoke}\n{hermes}"),
        format!("<minimax:tool_call>{invoke}</minimax:tool_call>\n{hermes}"),
        format!("<tool_call>{invoke}</tool_call>\n{hermes}"),
    ] {
        let parsed = parse_tool_calls(&text, Some(&tools()));
        assert!(
            parsed
                .tool_calls
                .iter()
                .all(|call| call.name == "get_weather"),
            "{text:?}: {parsed:?}"
        );
        assert_eq!(assert_no_orphan(&text), 0, "{text:?}");
    }
    // A Hermes call first still streams.
    let text = format!("{hermes}\n{invoke}");
    assert_eq!(assert_no_orphan(&text), 1);
}

/// A DSML region that yields no DSML call is prose to the final parse, so a
/// `<tool_call>` inside it (Granite-wrapped or not) or another streamed
/// family's opener is the reply's first call there. The streamer reads the
/// region as DSML, so it locks those families out rather than stream a later
/// call the final parse drops or puts under another index (#3973).
#[test]
fn a_call_opener_inside_a_dsml_region_keeps_later_calls_from_streaming() {
    let open = "<\u{ff5c}DSML\u{ff5c}tool_calls>";
    let close = "</\u{ff5c}DSML\u{ff5c}tool_calls>";
    let weather =
        r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>"#;
    let time = r#"<tool_call>{"name": "get_time", "arguments": {"tz": "UTC"}}</tool_call>"#;
    let bare = "<function=get_time><parameter=tz>UTC</parameter></function>";
    let invoke = r#"<invoke name="get_weather"><parameter name="city">Paris</parameter></invoke>"#;
    for text in [
        format!("{open}<response>{weather}{close} {bare}"),
        format!("{open}{weather}{close} {bare}"),
        format!("{open}{weather}{close} {time}"),
        format!("{open}{invoke}{close} {bare}"),
    ] {
        let parsed = parse_tool_calls(&text, Some(&tools()));
        assert_eq!(parsed.tool_calls[0].name, "get_weather", "{text:?}");
        assert_eq!(assert_no_orphan(&text), 0, "{text:?}");
    }
    // A region with no opener in it leaves a later bare call streaming.
    let text = format!("{open}x{close} {bare}");
    assert_eq!(assert_no_orphan(&text), 1);
}

/// Granite 3.x `<|tool_call|>` lists stream each call the final parse
/// returns, under its index, for every chunking: one call, several, prose on
/// either side, a truncated list, and a list after or before a Hermes call
/// (#4018).
#[test]
fn granite_tool_call_lists_stream_without_orphans() {
    use crate::server::tool_calls::granite_native::tests::CASES;
    let mut streamed = Vec::new();
    for (raw, _, calls) in CASES {
        let n = assert_no_orphan(raw);
        assert!(n <= calls.len(), "{raw:?}");
        streamed.push(n);
    }
    // Every list that owns the reply streams all of its calls; the list
    // after a Hermes call does not stream.
    assert_eq!(streamed, [1, 2, 1, 1, 0, 1, 2, 0, 1, 1, 1, 1, 1, 1, 1, 1]);
}

#[test]
fn a_granite_marker_inside_hermes_arguments_streams_the_hermes_call() {
    for raw in [
        r#"<tool_call>{"name": "get_weather", "arguments": {"city": "<|tool_call|>[1]"}}</tool_call>"#,
        r#"<tool_call>{"name": "get_weather", "arguments": {"city": "<|tool_call|>[x"}}</tool_call> after"#,
    ] {
        assert_eq!(assert_no_orphan(raw), 1, "{raw:?}");
    }
}

#[path = "incremental_residual_tests.rs"]
mod residual;

#[path = "incremental_divergence_tests.rs"]
mod divergence;

#[path = "incremental_thinking_tests.rs"]
mod thinking_residuals;
