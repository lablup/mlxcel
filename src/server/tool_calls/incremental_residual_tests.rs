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
        assert_calls(&text, names, names.len());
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
        assert_calls(&text, &["get_time"], 1);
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
/// sent. The final parse trims the reply, so the stream holds whitespace at
/// the end of a call body until a byte that is not whitespace follows.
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
        assert_calls(text, &["get_weather"], 1);
        let parsed = parse_tool_calls(text, Some(&tools()));
        assert_eq!(parsed.tool_calls[0].arguments, args, "{text:?}");
    }
    // Whitespace inside a complete call is still streamed.
    assert_calls(
        "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"P a\" }}</tool_call>",
        &["get_weather"],
        1,
    );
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

/// Item 8: a repeated `name` in a call the reply ends inside. The stream
/// starts the call only when the first name and object arguments came before
/// the repeat, and the final parse keeps exactly that call.
#[test]
fn a_truncated_call_with_a_repeated_name_is_never_orphaned() {
    assert_calls(
        r#"<tool_call>{"name": "get_weather", "name": "get_time", "arguments": {"a"#,
        &[],
        0,
    );
    assert_calls(
        r#"<tool_call>{"name": "get_weather", "arguments": {"a": 1}, "name": "get_time", "x"#,
        &["get_weather"],
        1,
    );
    // A complete call is the final emission's, under its last name.
    assert_calls(
        r#"<tool_call>{"name": "get_weather", "name": "get_time", "arguments": {}}</tool_call>"#,
        &["get_time"],
        0,
    );
}

/// Trailing whitespace of a JSON call body is held back, up to the bound.
#[test]
fn trailing_whitespace_is_held_up_to_the_bound() {
    use crate::server::tool_calls::incremental::{MAX_TRAILING_WS, hold_trailing_ws};
    assert_eq!(hold_trailing_ws("ab"), Some("ab"));
    assert_eq!(hold_trailing_ws("ab \n"), Some("ab"));
    assert_eq!(hold_trailing_ws("  "), None);
    assert_eq!(hold_trailing_ws(""), Some(""));
    let at_bound = format!("ab{}", " ".repeat(MAX_TRAILING_WS));
    assert_eq!(hold_trailing_ws(&at_bound), Some("ab"));
    let past_bound = format!("ab{}", " ".repeat(MAX_TRAILING_WS + 1));
    assert_eq!(hold_trailing_ws(&past_bound), Some(past_bound.as_str()));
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
