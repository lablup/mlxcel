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

//! Stream orphans left after #4019 (#4040): every call the streamer starts is
//! the call the final parse returns at its index, with the same arguments.

use super::*;

const WEATHER: &str =
    r#"<tool_call>{"name": "get_weather", "arguments": {"city": "P"}}</tool_call>"#;

/// The final calls for `text` as (name, arguments) pairs.
fn final_calls(text: &str) -> Vec<(String, String)> {
    parse_tool_calls(text, Some(&tools()))
        .tool_calls
        .into_iter()
        .map(|call| (call.name, call.arguments))
        .collect()
}

fn final_names(text: &str) -> Vec<String> {
    final_calls(text)
        .into_iter()
        .map(|(name, _)| name)
        .collect()
}

/// Item 1: a MiniMax M2 invoke or bare `<function=` call after a DSML block
/// with no DSML call streams as the call the final parse returns.
#[test]
fn an_invoke_after_an_empty_dsml_block_is_never_orphaned() {
    for later in [
        r#"<invoke name="get_time"><parameter name="tz">UTC</parameter></invoke>"#,
        "<function=get_time><parameter=tz>UTC</parameter></function>",
    ] {
        let text = format!("<｜DSML｜tool_calls>junk</｜DSML｜tool_calls> M {later} N");
        assert_eq!(final_names(&text), ["get_time"], "{text}");
        assert_no_orphan(&text);
    }
}

/// Item 3: a `<think>` block inside an argument string is argument text on
/// both paths.
#[test]
fn a_think_block_inside_streamed_arguments_matches_the_final_call() {
    for text in [
        r#"<tool_call>{"name": "get_time", "arguments": {"tz": "<think>x</think>UTC"}}</tool_call>"#,
        r#"Q <tool_call>{"name": "get_time", "arguments": {"tz": "a <think>x</think> b"}}</tool_call>"#,
        r#"<|tool_call|>[{"name": "get_time", "arguments": {"tz": "<think>x</think>"}}]"#,
        r#"[TOOL_CALLS]get_time[ARGS]{"tz": "<think>x</think>UTC"}"#,
        "<tool_call><function=get_time><parameter=tz><think>x</think>UTC</parameter></function></tool_call>",
    ] {
        let calls = final_calls(text);
        assert_eq!(calls.len(), 1, "{text}");
        assert!(calls[0].1.contains("<think>x</think>"), "{text}: {calls:?}");
        assert_eq!(assert_no_orphan(text), 1, "{text}");
    }
}

/// Item 4: a repeated key in a call object keeps its first value on both
/// paths, so the next call keeps its index.
#[test]
fn duplicate_keys_in_a_call_object_never_orphan_the_next_call() {
    for (first, kept) in [
        (
            r#"{"name": "get_time", "arguments": 5, "arguments": {}}"#,
            None,
        ),
        (
            r#"{"name": "get_time", "arguments": {}, "arguments": 5}"#,
            Some(("get_time", "{}")),
        ),
        (
            r#"{"name": "get_time", "arguments": {"tz": "A"}, "arguments": {"tz": "B"}}"#,
            Some(("get_time", r#"{"tz": "A"}"#)),
        ),
        (
            r#"{"name": "get_time", "arguments": {}, "name": "get_weather"}"#,
            Some(("get_time", "{}")),
        ),
        (
            r#"{"name": "get_time", "arguments": {}, "name": 5}"#,
            Some(("get_time", "{}")),
        ),
        (
            r#"{"name": "get_time", "name": "get_weather", "arguments": {}}"#,
            Some(("get_time", "{}")),
        ),
        (r#"{"name": 5, "name": "get_time", "arguments": {}}"#, None),
    ] {
        for text in [
            format!("<tool_call>{first}</tool_call>{WEATHER}"),
            format!("<tool_call>{first}</tool_call> x {WEATHER} y"),
            format!(
                r#"<|tool_call|>[{first}, {{"name": "get_weather", "arguments": {{"city": "P"}}}}]"#
            ),
            format!(
                r#"[TOOL_CALLS] [{first}, {{"name": "get_weather", "arguments": {{"city": "P"}}}}]"#
            ),
        ] {
            let mut expected: Vec<(String, String)> = kept
                .map(|(name, args)| (name.to_string(), args.to_string()))
                .into_iter()
                .collect();
            expected.push(("get_weather".to_string(), r#"{"city": "P"}"#.to_string()));
            assert_eq!(final_calls(&text), expected, "{text}");
            assert_no_orphan(&text);
        }
    }
    // Llama 3 keys, and a call the reply ends inside.
    for (text, names) in [
        (
            r#"<|python_tag|>[{"name": "get_time", "parameters": 5, "parameters": {}}, {"name": "get_weather", "parameters": {"city": "P"}}]"#,
            &["get_weather"][..],
        ),
        (
            r#"<|python_tag|>[{"name": "get_time", "arguments": 5, "parameters": {}}, {"name": "get_weather", "parameters": {"city": "P"}}]"#,
            &["get_weather"][..],
        ),
        (
            r#"<|python_tag|>[{"name": "get_time", "arguments": {}, "parameters": 5}, {"name": "get_weather", "parameters": {"city": "P"}}]"#,
            &["get_time", "get_weather"][..],
        ),
        (
            r#"<tool_call>{"name": "get_weather", "arguments": {"city": "P"}}</tool_call><tool_call>{"name": "get_time", "arguments": {}, "arguments": {"#,
            &["get_weather", "get_time"][..],
        ),
    ] {
        assert_eq!(final_names(text), names, "{text}");
        assert_no_orphan(text);
    }
}

/// Item 4: an Inkling invoke body that repeats `name` keeps the first one on
/// both paths, as a JSON call object does.
#[test]
fn an_inkling_invoke_with_a_repeated_name_keeps_the_first() {
    let header = |name: &str| format!("<|message_model|>{name}<|content_invoke_tool_json|>");
    let weather = format!(
        r#"{}{{"name":"get_weather","args":{{"city":"P"}}}}<|end_message|>"#,
        header("get_weather")
    );
    for body in [
        r#"{"name":"get_time","args":{},"name":"get_weather"}"#,
        r#"{"name":"get_time","name":"get_weather","args":{}}"#,
        r#"{"name":"get_time","name":"get_weather"}"#,
    ] {
        let text = format!("{}{body}<|end_message|>{weather}", header("get_time"));
        assert_eq!(final_names(&text), ["get_time", "get_weather"], "{text}");
        let streamed = assert_streams_like_final(&text, None, false);
        assert_eq!(streamed[&0].name, "get_time", "{text}");
    }
}

/// Item 5: trailing whitespace of a cut-off call is argument text on both
/// paths, however long it runs.
#[test]
fn trailing_whitespace_of_a_cut_off_call_matches_the_final_call() {
    for ws in [" ".repeat(3), " ".repeat(300), "\n  ".repeat(200)] {
        for head in [
            r#"<tool_call>{"name": "get_time", "arguments": {"tz": "UTC","#,
            r#"<|tool_call|>[{"name": "get_time", "arguments": {"tz": "UTC","#,
            r#"[TOOL_CALLS]get_time[ARGS]{"tz": "UTC","#,
        ] {
            let text = format!("{head}{ws}");
            let calls = final_calls(&text);
            assert_eq!(calls.len(), 1, "{head}");
            assert!(calls[0].1.ends_with(&ws), "{head}: {:?}", calls[0].1);
            assert_eq!(assert_no_orphan(&text), 1, "{head}");
        }
    }
}

/// Item 4: a repeated `args` in an Inkling invoke body keeps its first
/// value on both paths, as a JSON call object's arguments do, and an escaped
/// spelling of a key is the same key on both paths.
#[test]
fn an_inkling_invoke_with_repeated_args_keeps_the_first() {
    let header = "<|message_model|>get_time<|content_invoke_tool_json|>";
    for (body, kept) in [
        (
            r#"{"name":"get_time","args":{"tz":"A"},"args":{"tz":"B"}}"#,
            Some(r#"{"tz":"A"}"#),
        ),
        (
            r#"{"name":"get_time","args":{"tz":"A"},"\u0061rgs":{"tz":"B"}}"#,
            Some(r#"{"tz":"A"}"#),
        ),
        (
            r#"{"name":"get_time","args":{"tz":"A"},"args":5}"#,
            Some(r#"{"tz":"A"}"#),
        ),
        (r#"{"name":"get_time","args":5,"args":{"tz":"B"}}"#, None),
    ] {
        let text = format!("{header}{body}<|end_message|>");
        let expected: Vec<(String, String)> = kept
            .map(|args| ("get_time".to_string(), args.to_string()))
            .into_iter()
            .collect();
        assert_eq!(final_calls(&text), expected, "{text}");
        let streamed = assert_streams_like_final(&text, None, false);
        assert_eq!(streamed.len(), expected.len(), "{text}: {streamed:?}");
    }
}

/// Item 4: an escaped spelling of a repeated `name` is the same key on both
/// paths, so the first name still wins.
#[test]
fn an_escaped_repeated_name_keeps_the_first() {
    for text in [
        r#"<tool_call>{"name": "get_time", "\u006eame": "get_weather", "arguments": {}}</tool_call>"#,
        r#"<tool_call>{"\u006eame": "get_time", "name": "get_weather", "arguments": {}}</tool_call>"#,
    ] {
        assert_eq!(final_names(text), ["get_time"], "{text}");
        let streamed = assert_streams_like_final(text, None, false);
        assert_eq!(streamed[&0].name, "get_time", "{text}");
        assert_no_orphan(text);
    }
}

/// Item 4: the call objects the streamer never streams (GLM-4.7's JSON
/// fallback bodies inside `<tool_call>`) follow the same first-key rule, so
/// every JSON call path names the tool the model wrote first.
#[test]
fn glm_json_fallback_bodies_keep_the_first_repeated_key() {
    for text in [
        r#"<tool_call>{"function": "get_time", "function": "get_weather", "arguments": {}}</tool_call>"#,
        r#"<tool_call>{"tool": {"name": "get_time", "name": "get_weather", "arguments": {}}}</tool_call>"#,
        r#"<tool_call>{"tool": {"name": "get_time", "arguments": {}}, "tool": {"name": "get_weather", "arguments": {}}}</tool_call>"#,
    ] {
        assert_eq!(
            final_calls(text),
            [("get_time".to_string(), "{}".to_string())],
            "{text}"
        );
        assert_no_orphan(text);
    }
}
