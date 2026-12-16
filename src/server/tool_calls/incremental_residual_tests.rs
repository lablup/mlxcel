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

//! Stream orphans left after #3978 (#4019): every call the streamer starts is
//! one the final parse returns, at the same index.

use super::*;

const HERMES_TIME: &str = r#"<tool_call>{"name": "get_time", "arguments": {}}</tool_call>"#;

/// The names the final parse returns for `text`.
fn final_names(text: &str) -> Vec<String> {
    parse_tool_calls(text, Some(&tools()))
        .tool_calls
        .into_iter()
        .map(|call| call.name)
        .collect()
}

/// How many of `calls` final calls the stream starts for `text`: none of a
/// bare JSON reply, whose calls the final plan sends (#4084).
fn streamed(text: &str, calls: usize) -> usize {
    let bare =
        text.starts_with('{') || (text.starts_with('[') && !text.starts_with("[TOOL_CALLS]"));
    if bare { 0 } else { calls }
}

/// Assert no orphan, the final calls, and how many calls the stream starts.
fn assert_calls(text: &str, names: &[&str], streams: usize) {
    assert_eq!(final_names(text), names, "{text}");
    assert_eq!(assert_no_orphan(text), streams, "{text}");
}

/// Item 1: text after a `<|python_tag|>` value is inside the tag's block,
/// which the stream suppresses; the call before it is kept.
#[test]
fn a_python_tag_call_keeps_its_call_before_trailing_text() {
    assert_calls(
        r#"<|python_tag|>{"name": "get_weather", "parameters": {"city": "P"}} trailing text"#,
        &["get_weather"],
        1,
    );
    assert_calls(
        r#"<|python_tag|>[{"name": "get_weather", "parameters": {}}, {"name": "get_time", "parameters": {}}] then text"#,
        &["get_weather", "get_time"],
        2,
    );
}

/// Item 2: a reply that starts with a Mistral call belongs to it, so markup
/// of another family right after the call neither wins nor orphans it.
#[test]
fn a_mistral_call_keeps_the_reply_from_markup_after_it() {
    for later in [
        HERMES_TIME,
        r#"<invoke name="get_time"></invoke>"#,
        "<function=get_time>{}</function>",
    ] {
        assert_calls(
            &format!(r#"[TOOL_CALLS]get_weather[ARGS]{{"city": "P"}}{later}"#),
            &["get_weather"],
            1,
        );
    }
    assert_calls(
        &format!(r#"[TOOL_CALLS] [{{"name": "get_weather", "arguments": {{}}}}] {HERMES_TIME}"#),
        &["get_weather"],
        1,
    );
}

/// Item 8: a reply that ends inside a call element keeps the call the stream
/// started, with the arguments it sent, in every JSON family.
#[test]
fn a_truncated_json_call_keeps_the_started_call() {
    for (text, names) in [
        (
            r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Pa"#.to_string(),
            &["get_weather"][..],
        ),
        (
            format!(r#"{HERMES_TIME}<tool_call>{{"name": "get_weather", "arguments": {{"city": "Pa"#),
            &["get_time", "get_weather"],
        ),
        (
            r#"[TOOL_CALLS] [{"name": "get_time", "arguments": {}}, {"name": "get_weather", "arguments": {"city": "Pa"#.into(),
            &["get_time", "get_weather"],
        ),
        (
            r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Pa"#.into(),
            &["get_weather"],
        ),
        (
            r#"<|python_tag|>{"name": "get_weather", "parameters": {"city": "Pa"#.into(),
            &["get_weather"],
        ),
        (
            r#"<|python_tag|>[{"name": "get_time", "parameters": {}}, {"name": "get_weather", "parameters": {"city": "Pa"#.into(),
            &["get_time", "get_weather"],
        ),
        (
            r#"{"name": "get_weather", "parameters": {"city": "Pa"#.into(),
            &["get_weather"],
        ),
        (
            r#"[{"name": "get_time", "parameters": {}}, {"name": "get_weather", "parameters": {"city": "Pa"#.into(),
            &["get_time", "get_weather"],
        ),
        (
            r#"<|tool_call|>[{"name": "get_time", "arguments": {}}, {"name": "get_weather", "arguments": {"city": "Pa"#.into(),
            &["get_time", "get_weather"],
        ),
    ] {
        assert_calls(&text, names, streamed(&text, names.len()));
        let parsed = parse_tool_calls(&text, Some(&tools()));
        let last = parsed.tool_calls.last().unwrap();
        assert_eq!(last.arguments, r#"{"city": "Pa"#, "{text}");
    }
}

/// Item 8: a cut-off element whose arguments never became an object was not
/// started, and the final parse drops it.
#[test]
fn a_truncated_call_without_object_arguments_is_not_started() {
    for text in [
        r#"<|tool_call|>[{"name": "get_weather", "#,
        r#"<|tool_call|>[{"name": "get_weather", "arguments": "{\"city"#,
        r#"<tool_call>{"name": "get_weather", "arguments": "{\"ci"#,
    ] {
        assert_calls(text, &[], 0);
    }
}

/// Item 8: an element whose arguments are not an object (a string that does
/// not encode one, a scalar, or none) is dropped by the final parse; the
/// stream must not start it, and the next call keeps its index.
#[test]
fn an_element_without_object_arguments_shifts_no_index() {
    for text in [
        format!(r#"<tool_call>{{"name": "get_weather", "arguments": "oops"}}</tool_call>{HERMES_TIME}"#),
        r#"[TOOL_CALLS] [{"name": "get_weather", "arguments": "oops"}, {"name": "get_time", "arguments": {}}]"#.into(),
        r#"<|tool_call|>[{"name": "get_weather", "arguments": "oops"}, {"name": "get_time", "arguments": {}}]"#.into(),
        r#"<|python_tag|>[{"name": "get_weather", "parameters": "oops"}, {"name": "get_time", "parameters": {}}]"#.into(),
        r#"[{"name": "get_weather", "parameters": "oops"}, {"name": "get_time", "parameters": {}}]"#.into(),
        r#"<|tool_call|>[{"name": "get_weather", "arguments": 5}, {"name": "get_time", "arguments": {}}]"#.into(),
        r#"<|tool_call|>[{"name": "get_weather"}, {"name": "get_time", "arguments": {}}]"#.into(),
        r#"[TOOL_CALLS]get_weather[ARGS]"oops"get_time[ARGS]{}"#.into(),
    ] {
        assert_calls(&text, &["get_time"], streamed(&text, 1));
    }
    // A string that encodes an object is the arguments, sent at its close.
    assert_calls(
        r#"<|tool_call|>[{"name": "get_weather", "arguments": "{\"city\": \"P\"}"}, {"name": "get_time", "arguments": {}}]"#,
        &["get_weather", "get_time"],
        2,
    );
}

/// Item 10: once a Granite list owns the reply, a marker inside a later
/// Hermes block is that block's text, on the stream as in the final parse.
#[test]
fn a_granite_marker_inside_a_later_hermes_block_streams_no_call() {
    let list = r#"<|tool_call|>[{"name": "get_time", "arguments": {}}]"#;
    for block in [
        r#"<tool_call><|tool_call|>[{"name": "get_weather", "arguments": {}}]</tool_call>"#,
        r#"<tool_call>{"name": "get_weather", "arguments": {}} <|tool_call|>[{"name": "get_weather", "arguments": {}}]</tool_call>"#,
    ] {
        assert_calls(&format!("{list} x {block} y"), &["get_time"], 1);
    }
}

/// Item 8: a reply cut off after whitespace keeps the arguments the stream
/// sent, whitespace included (#4040).
#[test]
fn a_truncated_call_ending_in_whitespace_keeps_the_streamed_arguments() {
    for (text, args) in [
        (
            "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Pa ",
            "{\"city\": \"Pa",
        ),
        (
            "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\n  \"city\": \"Pa\",\n  ",
            "{\n  \"city\": \"Pa\",",
        ),
        (
            "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Pa \n",
            "{\"city\": \"Pa",
        ),
        (
            "[TOOL_CALLS] [{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Pa ",
            "{\"city\": \"Pa",
        ),
        (
            "<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Pa ",
            "{\"city\": \"Pa",
        ),
        (
            "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Pa ",
            "{\"city\": \"Pa",
        ),
        (
            "<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Pa\u{a0} ",
            "{\"city\": \"Pa",
        ),
    ] {
        assert_calls(text, &["get_weather"], streamed(text, 1));
        let parsed = parse_tool_calls(text, Some(&tools()));
        let tail = &text[text.trim_end().len()..];
        assert_eq!(
            parsed.tool_calls[0].arguments,
            format!("{args}{tail}"),
            "{text:?}"
        );
    }
    // Whitespace inside a complete call is still streamed.
    assert_calls(
        "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"P a\" }}</tool_call>",
        &["get_weather"],
        1,
    );
}

/// A call whose arguments are complete JSON ended before the reply's trailing
/// whitespace, so it keeps them as written (#4040), and only the last call
/// of a cut-off reply takes the whitespace.
#[test]
fn complete_calls_followed_by_whitespace_keep_their_arguments() {
    for text in [
        "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Pa\"}}</tool_call>  \n",
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Pa\"}  \n",
        "<tool_call>{\"name\": \"get_time\", \"arguments\": {}}</tool_call> <tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Pa\"}} \n",
    ] {
        let parsed = parse_tool_calls(text, Some(&tools()));
        let last = parsed.tool_calls.last().expect("a call");
        assert_eq!(last.arguments, "{\"city\": \"Pa\"}", "{text:?}");
    }
    let parsed = parse_tool_calls(
        "<tool_call>{\"name\": \"get_time\", \"arguments\": {\"tz\": \"U\"}}</tool_call><tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Pa \n",
        Some(&tools()),
    );
    assert_eq!(parsed.tool_calls[0].arguments, "{\"tz\": \"U\"}");
    assert_eq!(parsed.tool_calls[1].arguments, "{\"city\": \"Pa \n");
}

/// Item 5a: a thinking block inside a call's argument string leaves no seam
/// in the arguments.
#[test]
fn a_thinking_seam_never_reaches_call_arguments() {
    for text in [
        "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"<resp<think>x</think>onse>\"}}</tool_call>",
        "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"<response> <think>x</think>y\"}}</tool_call>",
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"<response><think>x</think>y\"}",
    ] {
        let parsed = parse_tool_calls(text, Some(&tools()));
        assert_eq!(parsed.tool_calls.len(), 1, "{text}");
        assert!(
            !parsed.tool_calls[0].arguments.contains('\u{FDD0}'),
            "{parsed:?}"
        );
    }
}

/// Item 8: a repeated `name` in a call the reply ends inside. Both paths
/// keep the first name (#4040), so the call the stream starts is the one the
/// final parse keeps.
#[test]
fn a_truncated_call_with_a_repeated_name_is_never_orphaned() {
    assert_calls(
        r#"<tool_call>{"name": "get_weather", "name": "get_time", "arguments": {"a"#,
        &["get_weather"],
        1,
    );
    assert_calls(
        r#"<tool_call>{"name": "get_weather", "arguments": {"a": 1}, "name": "get_time", "x"#,
        &["get_weather"],
        1,
    );
    assert_calls(
        r#"<tool_call>{"name": "get_weather", "name": "get_time", "arguments": {}}</tool_call>"#,
        &["get_weather"],
        1,
    );
}

/// Mistral models write prose before `[TOOL_CALLS]` and repeat the marker
/// before each call: every call streams and is returned (#4038, a
/// ministral-3-3b reply).
#[test]
fn mistral_calls_after_prose_and_repeated_markers_stream_without_orphans() {
    let paris = r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}"#;
    let tokyo = r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Tokyo"}"#;
    for text in [
        format!("Checking now.\n\n{paris}{tokyo}"),
        format!("{paris}{tokyo}"),
        format!("{paris} {tokyo} Both requests are sent."),
        format!("Checking now. {paris}{tokyo} Both requests are sent."),
    ] {
        assert_calls(&text, &["get_weather", "get_weather"], 2);
    }
    assert_calls(&format!("Checking now. {paris}"), &["get_weather"], 1);
    // Another family's opener first keeps the reply.
    assert_calls(&format!("{HERMES_TIME} {paris}"), &["get_time"], 1);
}

/// #4084 item 1: text after a streamed call can hand the reply to a parser
/// the dispatcher prefers (a Harmony header, another family's block), which
/// used to drop the call or change its arguments after the stream had sent
/// it. The calls a stream sends are the reply's calls on both paths.
#[test]
fn a_streamed_call_binds_the_final_parse_against_later_markup() {
    const PYTHON_TIME: &str = r#"<|python_tag|>{"name": "get_time", "parameters": {}}"#;
    const QWEN_TIME: &str = "<function=get_time><parameter=tz>UTC</parameter></function>";
    for (text, arguments) in [
        // A Harmony header owned the whole reply and returned no call.
        (
            format!("{PYTHON_TIME} a<|channel|>analysis<|message|> "),
            "{}",
        ),
        (
            "[TOOL_CALLS]get_time[ARGS]{}<|end|>A<|channel|>final<|message|>".to_string(),
            "{}",
        ),
        (
            r#"<|channel|>final<|message|><|tool_call|>[{"name": "get_time", "arguments": {}}]"#
                .to_string(),
            "{}",
        ),
        // Another family's call replaced the streamed one's arguments.
        (
            format!("{QWEN_TIME}<|tool_call>call:get_time{{}}<tool_call|>"),
            r#"{"tz":"UTC"}"#,
        ),
        (
            format!(
                r#"{PYTHON_TIME}<invoke name="get_time"><parameter name="tz">UTC</parameter></invoke>"#
            ),
            "{}",
        ),
    ] {
        assert_calls(&text, &["get_time"], 1);
        let parsed = parse_tool_calls(&text, Some(&tools()));
        assert_eq!(parsed.tool_calls[0].arguments, arguments, "{text}");
    }
}

/// #4084 item 1: a reply written in one format is not rebound, and a reply
/// whose stream sends nothing keeps the dispatcher's calls.
#[test]
fn a_single_format_reply_keeps_the_dispatcher_calls() {
    for text in [
        HERMES_TIME.to_string(),
        format!("{HERMES_TIME}{HERMES_TIME}"),
        r#"{"name": "get_time", "parameters": {"tz": "UTC"}}"#.to_string(),
        "<|tool_call_start|>[get_time(tz=\"UTC\")]<|tool_call_end|>".to_string(),
    ] {
        let parsed = parse_tool_calls(&text, Some(&tools()));
        assert!(parsed.errors.is_empty(), "{text}: {:?}", parsed.errors);
        assert!(!parsed.tool_calls.is_empty(), "{text}");
        assert_no_orphan(&text);
    }
}

/// #4084 item 1: a streamed call that another family's markup cut off before
/// it closed sent an unfinished fragment (`{"tz":"UTC"`, then the foreign
/// markup as argument text). It must not bind the parse: the reply's calls
/// never carry arguments that are not one whole JSON value, and the
/// dispatcher's reading of the reply stays.
#[test]
fn an_unfinished_streamed_fragment_does_not_bind_the_final_parse() {
    for text in [
        "<function=get_time><parameter=tz>UTC</parameter><|channel|>final<|message|>A",
        "<function=get_time><parameter=tz>UT<|channel|>final<|message|>A",
        r#"<tool_call>{"name": "get_time", "arguments": {"tz": "UTC"<|channel|>analysis<|message|>x"#,
        r#"[TOOL_CALLS]get_time[ARGS]{"tz": "UTC"<|channel|>final<|message|>x"#,
        r#"<|python_tag|>{"name": "get_time", "parameters": {"tz": "UTC"<|channel|>final<|message|>x"#,
    ] {
        let parsed = parse_tool_calls(text, Some(&tools()));
        for call in &parsed.tool_calls {
            assert!(
                serde_json::from_str::<serde_json::Value>(&call.arguments).is_ok(),
                "{text}: {call:?}"
            );
        }
        assert_eq!(
            parsed.format,
            Some(crate::server::tool_calls::ToolCallFormat::Harmony),
            "{text}"
        );
        assert!(parsed.tool_calls.is_empty(), "{text}: {parsed:?}");
    }
}
