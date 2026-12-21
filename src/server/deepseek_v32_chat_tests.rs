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

//! Golden renders for the DeepSeek-V3.2 chat template (#4123).
//!
//! Every expected string below is the output of mlx-lm's
//! `mlx_lm/chat_templates/deepseek_v32.py` `apply_chat_template` for the same
//! messages, captured once; the tests themselves need no Python.

use serde_json::{Value, json};

use super::apply_chat_template;

const BASIC_THINKING: &str = "<｜begin▁of▁sentence｜>S<｜User｜>U1<｜Assistant｜></think>A1<｜end▁of▁sentence｜><｜User｜>U2<｜Assistant｜><think>";
const BASIC_CHAT: &str = "<｜begin▁of▁sentence｜>S<｜User｜>U1<｜Assistant｜></think>A1<｜end▁of▁sentence｜><｜User｜>U2<｜Assistant｜></think>";
const BASIC_NO_GEN: &str = "<｜begin▁of▁sentence｜>S<｜User｜>U1<｜Assistant｜></think>A1<｜end▁of▁sentence｜><｜User｜>U2";
const BASIC_NO_GEN_CHAT: &str = "<｜begin▁of▁sentence｜>S<｜User｜>U1<｜Assistant｜></think>A1<｜end▁of▁sentence｜><｜User｜>U2<｜Assistant｜></think>";
const TOOL_CALL_THINKING: &str = "<｜begin▁of▁sentence｜>S\n\n## Tools\n\nYou have access to a set of tools you can use to answer the user's question.\nYou can invoke functions by writing a \"<｜DSML｜function_calls>\" block like the following as part of your reply to the user:\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"$FUNCTION_NAME\">\n<｜DSML｜parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜parameter>\n...\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"$FUNCTION_NAME2\">\n...\n</｜DSML｜invoke>\n</｜DSML｜function_calls>\n\nString and scalar parameters should be specified as is without any escaping or quotes, while lists and objects should use JSON format. The \"string\" attribute should be set to \"true\" for string type parameters and \"false\" for other types (numbers, booleans, arrays, objects).\n\nIf the thinking_mode is enabled, then after function results you should strongly consider outputting a thinking block. Here is an example:\n\n<｜DSML｜function_calls>\n...\n</｜DSML｜function_calls>\n\n<function_results>\n...\n</function_results>\n\n<think>...thinking about results</think>\n\nHere are the functions available in JSONSchema format:\n<functions>\n{\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}\n</functions>\n<｜User｜>Weather in Paris?<｜Assistant｜><think></think>\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n<｜DSML｜parameter name=\"days\" string=\"false\">2</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls><｜end▁of▁sentence｜>\n\n<function_results>\n<result>sunny</result>\n</function_results>\n\n<think>";
const DEVELOPER_RESPONSE_FORMAT: &str = "<｜begin▁of▁sentence｜>S\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{\"type\": \"json_object\"}<｜User｜>\n\n# The user's message is: D<｜Assistant｜><think>";
const REASONING_AFTER_LAST_USER: &str =
    "<｜begin▁of▁sentence｜><｜User｜>U<｜Assistant｜><think>R</think>A<｜end▁of▁sentence｜>";
const REASONING_BEFORE_LAST_USER: &str = "<｜begin▁of▁sentence｜><｜User｜>U<｜Assistant｜></think>A<｜end▁of▁sentence｜><｜User｜>V<｜Assistant｜><think>";

fn basic() -> Vec<Value> {
    vec![
        json!({"role": "system", "content": "S"}),
        json!({"role": "user", "content": "U1"}),
        json!({"role": "assistant", "content": "A1"}),
        json!({"role": "user", "content": "U2"}),
    ]
}

fn weather_tools() -> Vec<Value> {
    vec![json!({"type": "function", "function": {
        "name": "get_weather",
        "description": "Get weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    }})]
}

fn tool_call_conversation(arguments: Value) -> Vec<Value> {
    vec![
        json!({"role": "system", "content": "S"}),
        json!({"role": "user", "content": "Weather in Paris?"}),
        json!({"role": "assistant", "content": "", "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "get_weather", "arguments": arguments}
        }]}),
        json!({"role": "tool", "tool_call_id": "c1", "content": "sunny"}),
    ]
}

#[test]
fn basic_conversation_matches_reference_in_both_modes() {
    let messages = basic();
    let render = |thinking, generation| {
        apply_chat_template(&messages, None, thinking, generation).expect("renders")
    };
    assert_eq!(render(None, true), BASIC_THINKING);
    assert_eq!(render(Some(true), true), BASIC_THINKING);
    assert_eq!(render(Some(false), true), BASIC_CHAT);
    // Without a generation prompt the reference strips only the thinking
    // opener, so chat mode keeps its closed `</think>`.
    assert_eq!(render(None, false), BASIC_NO_GEN);
    assert_eq!(render(Some(false), false), BASIC_NO_GEN_CHAT);
}

#[test]
fn tool_call_and_result_match_reference() {
    let tools = weather_tools();
    // The wire form (a JSON string) and the server-normalized form (an
    // object) render the same DSML.
    for arguments in [
        json!("{\"city\": \"Paris\", \"days\": 2}"),
        json!({"city": "Paris", "days": 2}),
    ] {
        let messages = tool_call_conversation(arguments.clone());
        let thinking = apply_chat_template(&messages, Some(&tools), None, true).expect("renders");
        assert_eq!(thinking, TOOL_CALL_THINKING, "{arguments}");

        // Chat mode: the user turn and the results close the think block,
        // and the tool-calling assistant renders no empty thinking part.
        let chat =
            apply_chat_template(&messages, Some(&tools), Some(false), true).expect("renders");
        let expected = TOOL_CALL_THINKING
            .replace(
                "<\u{ff5c}Assistant\u{ff5c}><think></think>",
                "<\u{ff5c}Assistant\u{ff5c}></think>",
            )
            .strip_suffix("<think>")
            .map(|head| format!("{head}</think>"))
            .expect("thinking render ends with <think>");
        assert_eq!(chat, expected, "{arguments}");
    }
}

#[test]
fn developer_role_and_response_format_match_reference() {
    let messages = vec![
        json!({"role": "system", "content": "S", "response_format": {"type": "json_object"}}),
        json!({"role": "developer", "content": "D"}),
    ];
    let rendered = apply_chat_template(&messages, None, None, true).expect("renders");
    assert_eq!(rendered, DEVELOPER_RESPONSE_FORMAT);
    // An empty `response_format` is falsy in the reference and renders nothing.
    let empty = vec![
        json!({"role": "system", "content": "S", "response_format": {}}),
        json!({"role": "developer", "content": "D"}),
    ];
    assert_eq!(
        apply_chat_template(&empty, None, None, true).expect("renders"),
        "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>S<\u{ff5c}User\u{ff5c}>\n\n# The user's message is: D<\u{ff5c}Assistant\u{ff5c}><think>"
    );
}

#[test]
fn reasoning_renders_only_after_the_last_user_turn() {
    let after = vec![
        json!({"role": "user", "content": "U"}),
        json!({"role": "assistant", "content": "A", "reasoning_content": "R"}),
    ];
    assert_eq!(
        apply_chat_template(&after, None, None, false).expect("renders"),
        REASONING_AFTER_LAST_USER
    );
    let mut before = after.clone();
    before.push(json!({"role": "user", "content": "V"}));
    assert_eq!(
        apply_chat_template(&before, None, None, true).expect("renders"),
        REASONING_BEFORE_LAST_USER
    );
}

const MULTI_TOOL_THINKING: &str = "<｜begin▁of▁sentence｜>S\n\n## Tools\n\nYou have access to a set of tools you can use to answer the user's question.\nYou can invoke functions by writing a \"<｜DSML｜function_calls>\" block like the following as part of your reply to the user:\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"$FUNCTION_NAME\">\n<｜DSML｜parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜parameter>\n...\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"$FUNCTION_NAME2\">\n...\n</｜DSML｜invoke>\n</｜DSML｜function_calls>\n\nString and scalar parameters should be specified as is without any escaping or quotes, while lists and objects should use JSON format. The \"string\" attribute should be set to \"true\" for string type parameters and \"false\" for other types (numbers, booleans, arrays, objects).\n\nIf the thinking_mode is enabled, then after function results you should strongly consider outputting a thinking block. Here is an example:\n\n<｜DSML｜function_calls>\n...\n</｜DSML｜function_calls>\n\n<function_results>\n...\n</function_results>\n\n<think>...thinking about results</think>\n\nHere are the functions available in JSONSchema format:\n<functions>\n{\"name\": \"lookup\", \"description\": \"날씨 조회\", \"parameters\": {\"type\": \"object\", \"properties\": {\"q\": {\"type\": \"string\"}, \"n\": {\"type\": \"number\"}}}}\n</functions>\n<｜User｜>U<｜Assistant｜><think>plan</think>\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜parameter name=\"q\" string=\"true\">서울</｜DSML｜parameter>\n<｜DSML｜parameter name=\"n\" string=\"false\">1.5</｜DSML｜parameter>\n<｜DSML｜parameter name=\"flag\" string=\"false\">true</｜DSML｜parameter>\n<｜DSML｜parameter name=\"xs\" string=\"false\">[1, {\"k\": \"v\"}]</｜DSML｜parameter>\n<｜DSML｜parameter name=\"none\" string=\"false\">null</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜parameter name=\"q\" string=\"true\">x</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls><｜end▁of▁sentence｜>\n\n<function_results>\n<result>r1</result>\n<result>r2</result>\n</function_results>\n\n<think>ok</think>done<｜end▁of▁sentence｜>";
const MULTI_TOOL_NEXT_CHAT: &str = "<｜begin▁of▁sentence｜>S\n\n## Tools\n\nYou have access to a set of tools you can use to answer the user's question.\nYou can invoke functions by writing a \"<｜DSML｜function_calls>\" block like the following as part of your reply to the user:\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"$FUNCTION_NAME\">\n<｜DSML｜parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜parameter>\n...\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"$FUNCTION_NAME2\">\n...\n</｜DSML｜invoke>\n</｜DSML｜function_calls>\n\nString and scalar parameters should be specified as is without any escaping or quotes, while lists and objects should use JSON format. The \"string\" attribute should be set to \"true\" for string type parameters and \"false\" for other types (numbers, booleans, arrays, objects).\n\nIf the thinking_mode is enabled, then after function results you should strongly consider outputting a thinking block. Here is an example:\n\n<｜DSML｜function_calls>\n...\n</｜DSML｜function_calls>\n\n<function_results>\n...\n</function_results>\n\n<think>...thinking about results</think>\n\nHere are the functions available in JSONSchema format:\n<functions>\n{\"name\": \"lookup\", \"description\": \"날씨 조회\", \"parameters\": {\"type\": \"object\", \"properties\": {\"q\": {\"type\": \"string\"}, \"n\": {\"type\": \"number\"}}}}\n</functions>\n<｜User｜>U<｜Assistant｜></think>\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜parameter name=\"q\" string=\"true\">서울</｜DSML｜parameter>\n<｜DSML｜parameter name=\"n\" string=\"false\">1.5</｜DSML｜parameter>\n<｜DSML｜parameter name=\"flag\" string=\"false\">true</｜DSML｜parameter>\n<｜DSML｜parameter name=\"xs\" string=\"false\">[1, {\"k\": \"v\"}]</｜DSML｜parameter>\n<｜DSML｜parameter name=\"none\" string=\"false\">null</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜parameter name=\"q\" string=\"true\">x</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls><｜end▁of▁sentence｜>\n\n<function_results>\n<result>r1</result>\n<result>r2</result>\n</function_results>\n\n</think>done<｜end▁of▁sentence｜><｜User｜>again<｜Assistant｜></think>";
const MULTI_TOOL_NEXT_THINKING: &str = "<｜begin▁of▁sentence｜>S\n\n## Tools\n\nYou have access to a set of tools you can use to answer the user's question.\nYou can invoke functions by writing a \"<｜DSML｜function_calls>\" block like the following as part of your reply to the user:\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"$FUNCTION_NAME\">\n<｜DSML｜parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜parameter>\n...\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"$FUNCTION_NAME2\">\n...\n</｜DSML｜invoke>\n</｜DSML｜function_calls>\n\nString and scalar parameters should be specified as is without any escaping or quotes, while lists and objects should use JSON format. The \"string\" attribute should be set to \"true\" for string type parameters and \"false\" for other types (numbers, booleans, arrays, objects).\n\nIf the thinking_mode is enabled, then after function results you should strongly consider outputting a thinking block. Here is an example:\n\n<｜DSML｜function_calls>\n...\n</｜DSML｜function_calls>\n\n<function_results>\n...\n</function_results>\n\n<think>...thinking about results</think>\n\nHere are the functions available in JSONSchema format:\n<functions>\n{\"name\": \"lookup\", \"description\": \"날씨 조회\", \"parameters\": {\"type\": \"object\", \"properties\": {\"q\": {\"type\": \"string\"}, \"n\": {\"type\": \"number\"}}}}\n</functions>\n<｜User｜>U<｜Assistant｜></think>\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜parameter name=\"q\" string=\"true\">서울</｜DSML｜parameter>\n<｜DSML｜parameter name=\"n\" string=\"false\">1.5</｜DSML｜parameter>\n<｜DSML｜parameter name=\"flag\" string=\"false\">true</｜DSML｜parameter>\n<｜DSML｜parameter name=\"xs\" string=\"false\">[1, {\"k\": \"v\"}]</｜DSML｜parameter>\n<｜DSML｜parameter name=\"none\" string=\"false\">null</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜parameter name=\"q\" string=\"true\">x</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls><｜end▁of▁sentence｜>\n\n<function_results>\n<result>r1</result>\n<result>r2</result>\n</function_results>\n\n</think>done<｜end▁of▁sentence｜><｜User｜>again<｜Assistant｜><think>";
const DEVELOPER_TOOLS_CHAT: &str = "<｜begin▁of▁sentence｜>S\n\n## Tools\n\nYou have access to a set of tools you can use to answer the user's question.\nYou can invoke functions by writing a \"<｜DSML｜function_calls>\" block like the following as part of your reply to the user:\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"$FUNCTION_NAME\">\n<｜DSML｜parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜parameter>\n...\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"$FUNCTION_NAME2\">\n...\n</｜DSML｜invoke>\n</｜DSML｜function_calls>\n\nString and scalar parameters should be specified as is without any escaping or quotes, while lists and objects should use JSON format. The \"string\" attribute should be set to \"true\" for string type parameters and \"false\" for other types (numbers, booleans, arrays, objects).\n\nIf the thinking_mode is enabled, then after function results you should strongly consider outputting a thinking block. Here is an example:\n\n<｜DSML｜function_calls>\n...\n</｜DSML｜function_calls>\n\n<function_results>\n...\n</function_results>\n\n<think>...thinking about results</think>\n\nHere are the functions available in JSONSchema format:\n<functions>\n{\"name\": \"lookup\", \"description\": \"날씨 조회\", \"parameters\": {\"type\": \"object\", \"properties\": {\"q\": {\"type\": \"string\"}, \"n\": {\"type\": \"number\"}}}}\n</functions>\n<｜User｜>\n\n## Tools\n\nYou have access to a set of tools you can use to answer the user's question.\nYou can invoke functions by writing a \"<｜DSML｜function_calls>\" block like the following as part of your reply to the user:\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"$FUNCTION_NAME\">\n<｜DSML｜parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜parameter>\n...\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"$FUNCTION_NAME2\">\n...\n</｜DSML｜invoke>\n</｜DSML｜function_calls>\n\nString and scalar parameters should be specified as is without any escaping or quotes, while lists and objects should use JSON format. The \"string\" attribute should be set to \"true\" for string type parameters and \"false\" for other types (numbers, booleans, arrays, objects).\n\nIf the thinking_mode is enabled, then after function results you should strongly consider outputting a thinking block. Here is an example:\n\n<｜DSML｜function_calls>\n...\n</｜DSML｜function_calls>\n\n<function_results>\n...\n</function_results>\n\n<think>...thinking about results</think>\n\nHere are the functions available in JSONSchema format:\n<functions>\n{\"name\": \"lookup\", \"description\": \"날씨 조회\", \"parameters\": {\"type\": \"object\", \"properties\": {\"q\": {\"type\": \"string\"}, \"n\": {\"type\": \"number\"}}}}\n</functions>\n\n\n# The user's message is: D<｜Assistant｜></think>";

/// Several tool calls with typed and non-ASCII arguments, their results, a
/// final answer with reasoning, a following user turn in both modes, and a
/// developer turn that repeats the tool schemas. Captured from the reference
/// like the strings above.
#[test]
fn multi_tool_conversation_matches_reference() {
    let tools = vec![json!({"type": "function", "function": {
        "name": "lookup",
        "description": "날씨 조회",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "n": {"type": "number"}}}
    }})];
    let mut conversation = vec![
        json!({"role": "system", "content": "S"}),
        json!({"role": "user", "content": "U"}),
        json!({"role": "assistant", "content": "", "reasoning_content": "plan", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "lookup",
                "arguments": "{\"q\": \"서울\", \"n\": 1.5, \"flag\": true, \"xs\": [1, {\"k\": \"v\"}], \"none\": null}"}},
            {"id": "b", "type": "function", "function": {"name": "lookup", "arguments": "{\"q\": \"x\"}"}}
        ]}),
        json!({"role": "tool", "tool_call_id": "a", "content": "r1"}),
        json!({"role": "tool", "tool_call_id": "b", "content": "r2"}),
        json!({"role": "assistant", "content": "done", "reasoning_content": "ok"}),
    ];
    let render = |messages: &[Value], thinking, generation| {
        apply_chat_template(messages, Some(&tools), thinking, generation).expect("renders")
    };
    assert_eq!(render(&conversation, None, false), MULTI_TOOL_THINKING);
    conversation.push(json!({"role": "user", "content": "again"}));
    assert_eq!(
        render(&conversation, Some(false), true),
        MULTI_TOOL_NEXT_CHAT
    );
    assert_eq!(render(&conversation, None, true), MULTI_TOOL_NEXT_THINKING);

    let developer = vec![
        json!({"role": "system", "content": "S"}),
        json!({"role": "developer", "content": "D"}),
    ];
    assert_eq!(render(&developer, Some(false), true), DEVELOPER_TOOLS_CHAT);
}

#[test]
fn malformed_conversations_are_errors_not_panics() {
    let orphan_tool = vec![json!({"role": "tool", "content": "x"})];
    assert!(apply_chat_template(&orphan_tool, None, None, true).is_err());
    let unknown = vec![json!({"role": "narrator", "content": "x"})];
    assert!(apply_chat_template(&unknown, None, Some(false), true).is_err());
    // Thinking mode needs a reasoning trace on a final answer after the
    // last user turn, as the reference asserts.
    let bare = vec![
        json!({"role": "user", "content": "U"}),
        json!({"role": "assistant", "content": "A"}),
    ];
    assert!(apply_chat_template(&bare, None, None, true).is_err());
    assert!(apply_chat_template(&bare, None, Some(false), true).is_ok());
}

/// A long history renders in time linear in its length. The reference
/// recomputes the last user index for every message and rescans back to the
/// owning assistant for every tool result; on a request whose last user turn
/// comes first, or one long tool run, that is quadratic in the message count
/// (minutes of CPU for a request body of a few megabytes).
#[test]
fn long_histories_render_in_linear_time() {
    const N: usize = 100_000;
    let started = std::time::Instant::now();

    let mut systems = vec![json!({"role": "user", "content": "q"})];
    systems.extend((0..N).map(|_| json!({"role": "system", "content": ""})));
    for thinking in [true, false] {
        let prompt = apply_chat_template(&systems, None, Some(thinking), true).expect("renders");
        assert!(prompt.starts_with("<｜begin▁of▁sentence｜><｜User｜>q"));
    }

    let calls: Vec<Value> = (0..N)
        .map(|_| json!({"type": "function", "function": {"name": "f", "arguments": "{}"}}))
        .collect();
    let mut tool_run = vec![
        json!({"role": "user", "content": "q"}),
        json!({"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": calls}),
    ];
    tool_run.extend((0..N).map(|_| json!({"role": "tool", "content": "x"})));
    let prompt = apply_chat_template(&tool_run, None, Some(true), true).expect("renders");
    assert_eq!(prompt.matches("<result>x</result>").count(), N);
    assert!(prompt.ends_with("\n</function_results>\n\n<think>"));

    let elapsed = started.elapsed();
    assert!(
        elapsed < std::time::Duration::from_secs(20),
        "rendering took {elapsed:?}"
    );
}
