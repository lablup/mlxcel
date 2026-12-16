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

//! Final-parse tests for Granite 3.x `<|tool_call|>` lists (#4018). The
//! stream parity and incremental no-orphan tests run the same [`CASES`].

use super::*;
use crate::server::tool_calls::parse_tool_calls;
use crate::server::types::request::{FunctionDefinition, Tool};

/// `(raw reply, content, calls as (name, arguments))` for a request
/// declaring `get_weather` and `get_time`.
pub(in crate::server::tool_calls) const CASES: &[(&str, &str, &[(&str, &str)])] = &[
    // One call.
    (
        r#"<|tool_call|>[{"name": "get_weather", "arguments": {"city": "Seoul"}}]"#,
        "",
        &[("get_weather", r#"{"city": "Seoul"}"#)],
    ),
    // Several calls, as granite-3.3-2b-instruct writes them after prose.
    (
        concat!(
            "Checking now.\n\n",
            r#"<|tool_call|>[{"name": "get_weather", "arguments": {"city": "Paris"}}, "#,
            r#"{"name": "get_weather", "arguments": {"city": "Tokyo"}}]"#
        ),
        "Checking now.",
        &[
            ("get_weather", r#"{"city": "Paris"}"#),
            ("get_weather", r#"{"city": "Tokyo"}"#),
        ],
    ),
    // Prose after the list, arguments before the name (the GB10 checkpoint's
    // reply to "call get_weather, then write a sentence").
    (
        concat!(
            r#"<|tool_call|>[{"arguments": {"city": "Seoul"}, "name": "get_weather"}]"#,
            "I will report back once the result arrives."
        ),
        "I will report back once the result arrives.",
        &[("get_weather", r#"{"city": "Seoul"}"#)],
    ),
    // Truncated after a complete element: the complete calls are kept.
    (
        concat!(
            "Sure.\n",
            r#"<|tool_call|>[{"name": "get_weather", "arguments": {"city": "Paris"}}, "#,
            r#"{"name": "get_t"#
        ),
        "Sure.",
        &[("get_weather", r#"{"city": "Paris"}"#)],
    ),
    // Truncated inside the only element.
    (
        r#"Sure.<|tool_call|>[{"arguments": {"city": "Par"#,
        "Sure.",
        &[],
    ),
    // One object instead of a list.
    (
        r#"<|tool_call|> {"name": "get_time", "arguments": {"tz": "UTC"}}"#,
        "",
        &[("get_time", r#"{"tz": "UTC"}"#)],
    ),
    // Two lists with prose around them.
    (
        concat!(
            r#"A <|tool_call|>[{"name": "get_weather", "arguments": {"city": "P"}}] B"#,
            "\n",
            r#"<|tool_call|>[{"name": "get_time", "arguments": {"tz": "UTC"}}]"#,
            " C"
        ),
        "A  B\n C",
        &[
            ("get_weather", r#"{"city": "P"}"#),
            ("get_time", r#"{"tz": "UTC"}"#),
        ],
    ),
    // A marker that no list follows is dropped, the rest is prose.
    (
        "<|tool_call|> I cannot call that.",
        "I cannot call that.",
        &[],
    ),
    // A trailing comma keeps the element before it.
    (
        r#"<|tool_call|>[{"name": "get_time", "arguments": {}},] ok"#,
        "ok",
        &[("get_time", "{}")],
    ),
    // Markers inside the list's strings are the call's.
    (
        r#"<|tool_call|>[{"name": "get_weather", "arguments": {"city": "<tool_call>]</tool_call>"}}] done"#,
        "done",
        &[("get_weather", r#"{"city": "<tool_call>]</tool_call>"}"#)],
    ),
    // An escaped quote, a `]` and a marker inside a string, then an escaped
    // backslash right before the closing quote, stay inside the value.
    (
        r#"<|tool_call|>[{"name": "get_weather", "arguments": {"city": "a\"]<|tool_call|>\\"}}] tail"#,
        "tail",
        &[("get_weather", r#"{"city": "a\"]<|tool_call|>\\"}"#)],
    ),
    // A first Hermes call owns the reply; the later list is dropped.
    (
        concat!(
            r#"<tool_call>{"name": "get_time", "arguments": {}}</tool_call> x "#,
            r#"<|tool_call|>[{"name": "get_weather", "arguments": {}}] y"#
        ),
        "x  y",
        &[("get_time", "{}")],
    ),
    // A first list owns the reply; the later Hermes block is dropped.
    (
        concat!(
            r#"<|tool_call|>[{"name": "get_weather", "arguments": {}}] x "#,
            r#"<tool_call>{"name": "get_time", "arguments": {}}</tool_call> y"#
        ),
        "x  y",
        &[("get_weather", "{}")],
    ),
    // A Granite `<response>` wrapper after a first list is text; its block
    // is dropped.
    (
        concat!(
            r#"<|tool_call|>[{"name": "get_weather", "arguments": {}}] "#,
            r#"<response><tool_call>{"name": "get_time", "arguments": {}}</tool_call></response> z"#
        ),
        "<response></response> z",
        &[("get_weather", "{}")],
    ),
    // A first `<|python_tag|>` call runs to the end of the reply.
    (
        concat!(
            r#"<|python_tag|>{"name": "get_time", "parameters": {}} "#,
            r#"<|tool_call|>[{"name": "get_weather", "arguments": {}}]"#
        ),
        "",
        &[("get_time", "{}")],
    ),
    // A first bare Qwen3-Coder call owns the reply.
    (
        concat!(
            "<function=get_time><parameter=tz>UTC</parameter></function> ",
            r#"<|tool_call|>[{"name": "get_weather", "arguments": {}}] ok"#
        ),
        "ok",
        &[("get_time", r#"{"tz":"UTC"}"#)],
    ),
];

pub(in crate::server::tool_calls) fn tools() -> Vec<Tool> {
    ["get_weather", "get_time"]
        .into_iter()
        .map(|name| Tool {
            tool_type: "function".into(),
            function: FunctionDefinition {
                name: name.into(),
                description: None,
                parameters: Some(serde_json::json!({"type": "object"})),
            },
        })
        .collect()
}

#[test]
fn final_parse_returns_the_calls_and_keeps_markup_out_of_content() {
    let tools = tools();
    for (raw, content, calls) in CASES {
        let parsed = parse_tool_calls(raw, Some(&tools));
        assert_eq!(parsed.content, *content, "{raw:?}");
        let got: Vec<(&str, &str)> = parsed
            .tool_calls
            .iter()
            .map(|c| (c.name.as_str(), c.arguments.as_str()))
            .collect();
        assert_eq!(got, *calls, "{raw:?}");
        assert!(!parsed.content.contains(TOOL_CALL_LIST), "{raw:?}");
    }
}

#[test]
fn native_lists_report_the_granite_format() {
    let tools = tools();
    let parsed = parse_tool_calls(CASES[0].0, Some(&tools));
    assert_eq!(parsed.format, Some(ToolCallFormat::Granite));
    // A truncated list reports the cut, on a request that declares tools.
    let parsed = parse_tool_calls(CASES[3].0, Some(&tools));
    assert!(!parsed.errors.is_empty());
}

#[test]
fn no_tools_and_unknown_tools_keep_the_list_out_of_content() {
    for (raw, content, _) in CASES {
        let parsed = parse_tool_calls(raw, None);
        // Without tools a bare `<function=` block is text the model wrote,
        // on the stream and so in the content (#4082); only the list goes.
        if raw.contains("<function=") {
            assert!(!parsed.content.contains("<|tool_call|>"), "{raw:?}");
            assert!(parsed.content.starts_with("<function="), "{raw:?}");
            continue;
        }
        assert_eq!(parsed.content, *content, "{raw:?}");
    }
    let only_time = &tools()[1..];
    let parsed = parse_tool_calls(CASES[0].0, Some(only_time));
    assert!(parsed.tool_calls.is_empty());
    assert_eq!(parsed.content, "");
    let cleaned = crate::server::tool_calls::clean_structural_tokens(CASES[2].0);
    assert_eq!(cleaned, CASES[2].1);
}

#[test]
fn gemma4_and_the_granite_list_markers_do_not_collide() {
    // Gemma 4's `<|tool_call>` has no second pipe and its own parser.
    let gemma = "<|tool_call>call:get_time{tz:<|\"|>UTC<|\"|>}<tool_call|>";
    assert!(regions(gemma).is_empty());
    let parsed = parse_tool_calls(gemma, Some(&tools()));
    assert_eq!(parsed.format, Some(ToolCallFormat::Gemma4));
    assert_eq!(parsed.tool_calls.len(), 1);
}

#[test]
fn regions_end_with_the_json_value() {
    let text = r#"a<|tool_call|> [{"x": "]"}] b<|tool_call|>c<|tool_call|>[{"#;
    let found = regions(text);
    assert_eq!(found.len(), 3);
    assert_eq!(
        &text[found[0].span.clone()],
        r#"<|tool_call|> [{"x": "]"}]"#
    );
    assert!(found[0].complete);
    assert_eq!(&text[found[1].span.clone()], "<|tool_call|>");
    assert_eq!(found[1].value, None);
    assert_eq!(&text[found[2].span.clone()], "<|tool_call|>[{");
    assert!(!found[2].complete);
    assert_eq!(strip_regions(text), "a bc");
}

#[test]
fn ownership_follows_the_first_call_opener() {
    assert!(owns_reply(r#"Hi <|tool_call|>[] <tool_call>"#));
    for head in [
        "<tool_call>",
        "<function=f>",
        "<invoke name=\"f\">",
        "<|python_tag|>",
        "{\"name\": \"f\", \"arguments\": {}}",
        "[{\"name\": \"f\", \"parameters\": {}}]",
        "[TOOL_CALLS]f[ARGS]{}",
        "[TOOL_CALLS] [{\"name\": \"f\", \"arguments\": {}}]",
    ] {
        assert!(!owns_reply(&format!("{head} <|tool_call|>[]")), "{head}");
    }
    // A leading bracket that is not a call is prose before the list (#4019).
    for head in [
        "{\"a\": 1}",
        "[Note]",
        "[TOOL_CALLS] nope",
        "{\"name\": \"f\"}",
    ] {
        assert!(owns_reply(&format!("{head} <|tool_call|>[]")), "{head}");
    }
}

#[test]
fn a_marker_quoted_in_another_familys_arguments_stays_in_them() {
    let tools = tools();
    for (raw, city, content) in [
        (
            r#"<tool_call>{"name": "get_weather", "arguments": {"city": "<|tool_call|>[1]"}}</tool_call>"#,
            "<|tool_call|>[1]",
            "",
        ),
        (
            r#"<tool_call>{"name": "get_weather", "arguments": {"city": "<|tool_call|>[x"}}</tool_call> after"#,
            "<|tool_call|>[x",
            "after",
        ),
        (
            r#"<|python_tag|>{"name": "get_weather", "parameters": {"city": "<|tool_call|>[{"}}"#,
            "<|tool_call|>[{",
            "",
        ),
    ] {
        let parsed = parse_tool_calls(raw, Some(&tools));
        assert_eq!(parsed.tool_calls.len(), 1, "{raw:?}: {:?}", parsed.errors);
        let args: serde_json::Value =
            serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap_or_default();
        assert_eq!(args["city"], city, "{raw:?}");
        assert_eq!(parsed.content, content, "{raw:?}");
    }
    // A list outside the block is still dropped.
    let raw = concat!(
        r#"<tool_call>{"name": "get_time", "arguments": {"tz": "<|tool_call|>[]"}}</tool_call>"#,
        r#" <|tool_call|>[{"name": "get_weather", "arguments": {}}] done"#
    );
    let parsed = parse_tool_calls(raw, Some(&tools));
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "get_time");
    assert_eq!(parsed.content, "done");
}

#[test]
fn block_aware_regions_scan_each_byte_once() {
    // Many blocks ahead of one far marker, and many markers with no block:
    // both stay linear (the opener and marker searches are cached).
    let blocks = format!(
        "{}<|tool_call|>[{{}}] tail",
        "<tool_call>{}</tool_call>".repeat(50_000)
    );
    assert_eq!(regions_outside_blocks(&blocks).len(), 1);
    let markers = "<|tool_call|>x ".repeat(50_000);
    assert_eq!(regions_outside_blocks(&markers).len(), 50_000);
    assert_eq!(
        strip_unowned_regions(&markers).trim(),
        "x ".repeat(50_000).trim()
    );
}
